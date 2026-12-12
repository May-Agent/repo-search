//! Installing and replacing the per-user LaunchAgent.
//!
//! [`ensure_agent`] makes launchd's state match the [`AgentConfig`]: a byte
//! comparison of the rendered plist catches a moved binary or any other
//! changed input, and [`Check::Verify`] asks launchd itself whether the
//! service is loaded. The whole flow runs under an `flock(2)` file lock so
//! two `search` processes racing a first use bootstrap the agent once.
//!
//! It is synchronous — `launchctl` processes, the flock and the kqueue
//! waits are all short kernel waits — and callers run it inside
//! `spawn_blocking`.

use std::ffi::OsStr;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::Duration;

use askama::Template;

use super::kqueue::{DirWatch, ExitWatch};
use super::launchd::{
    LaunchAgent, ServerAgent, ServerConfig, TcpListen, default_tcp_for, domain, labels_for,
    user_default_tcp, user_labels,
};
use super::paths::{
    SocketPath, UserPaths, home, lock_path, log_path, login_home, plist_path, server_caches_dir,
    server_config_path, server_log_path, server_socket_path, socket_path,
};
use super::{DAEMON_IDLE_EXIT, SERVER_IDLE_EXIT, SOCKET_TIMEOUT, TEARDOWN_TIMEOUT};
use crate::protocol::BuildId;

/// One of the two LaunchAgents the client keeps current: the search
/// daemon or the embedding server.
pub enum Plist {
    /// The daemon's agent.
    Daemon(LaunchAgent),
    /// The embedding server's agent.
    Server(ServerAgent),
}

impl Plist {
    /// The rendered plist document.
    pub fn render(&self) -> Result<String, askama::Error> {
        match self {
            Self::Daemon(agent) => agent.render(),
            Self::Server(agent) => agent.render(),
        }
    }

    /// The launchd label.
    pub fn label(&self) -> &str {
        match self {
            Self::Daemon(agent) => &agent.label,
            Self::Server(agent) => &agent.label,
        }
    }

    /// The socket whose file presence fast-checks and the post-bootstrap
    /// wait verify.
    pub fn socket(&self) -> &Path {
        match self {
            Self::Daemon(agent) => agent.socket.as_path(),
            Self::Server(agent) => agent.socket.as_path(),
        }
    }

    /// The `StandardErrorPath` log file.
    pub fn stderr(&self) -> &Path {
        match self {
            Self::Daemon(agent) => &agent.stderr,
            Self::Server(agent) => &agent.stderr,
        }
    }
}

/// Everything the install flow touches; production values come from
/// [`AgentConfig::user`], test values from the tests.
pub struct AgentConfig {
    /// The launchd domain: `user/<uid>`.
    pub domain: String,
    /// Where the agent's plist is written.
    pub plist: PathBuf,
    /// The `flock(2)` file serializing installs.
    pub lock: PathBuf,
    /// The rendered agent: label, program, socket, idle exit and stderr
    /// log.
    pub agent: Plist,
    /// How long the bootout teardown and the socket wait may take.
    pub timeouts: Timeouts,
}

/// The two waits [`ensure_agent`] performs.
pub struct Timeouts {
    /// Waiting for the old daemon's exit after `bootout`.
    pub teardown: Duration,
    /// Waiting for launchd to bind the socket after `bootstrap`.
    pub socket: Duration,
}

impl AgentConfig {
    /// The real per-user agent: the `search` binary at `program`, the
    /// build identity the `--build` self-heal checks, the socket, plist,
    /// lock and log paths under `$HOME`, and the launchd labels
    /// [`super::launchd::user_labels`] chooses for that home.
    pub fn user(program: PathBuf) -> io::Result<Self> {
        let (label, _) = user_labels()?;
        Ok(Self {
            domain: domain(),
            plist: plist_path(&label)?,
            lock: lock_path()?,
            agent: Plist::Daemon(LaunchAgent {
                label,
                build: BuildId::of_file(&program)?.to_string(),
                program,
                socket: socket_path()?,
                idle_exit: DAEMON_IDLE_EXIT,
                model_cache: None,
                state_dir: None,
                server_socket: server_socket_path()?,
                stderr: log_path()?,
            }),
            timeouts: Timeouts {
                teardown: TEARDOWN_TIMEOUT,
                socket: SOCKET_TIMEOUT,
            },
        })
    }

    /// The real per-user embedding-server agent: a per-build alias of the
    /// `search` binary at `program`, `server.toml`'s bind, port and token
    /// file over the TCP default [`super::launchd::user_default_tcp`]
    /// gives `$HOME`, the build identity the `--build` self-heal checks,
    /// and the launchd labels [`super::launchd::user_labels`] chooses for
    /// `$HOME`.
    pub fn server(program: PathBuf) -> io::Result<Self> {
        let config = ServerConfig::load(&server_config_path()?, user_default_tcp()?)
            .map_err(io::Error::other)?;
        let program = program_alias(
            &UserPaths::user()?.state.join("bin"),
            &server_caches_dir()?,
            &program,
        )?;
        let (_, label) = user_labels()?;
        Ok(Self {
            domain: domain(),
            plist: plist_path(&label)?,
            lock: lock_path()?,
            agent: Plist::Server(ServerAgent {
                label,
                build: BuildId::of_file(&program)?.to_string(),
                program,
                socket: server_socket_path()?,
                idle_exit: SERVER_IDLE_EXIT,
                model_cache: None,
                token_file: config.token_file,
                tcp: config.tcp,
                stderr: server_log_path()?,
            }),
            timeouts: Timeouts {
                teardown: TEARDOWN_TIMEOUT,
                socket: SOCKET_TIMEOUT,
            },
        })
    }

    /// `<domain>/<label>`, the `launchctl` service target.
    pub fn service(&self) -> String {
        format!("{}/{}", self.domain, self.agent.label())
    }
}

/// Inputs for the per-user embedding-server agent before [`program_alias`]
/// hashes the binary and maintains `bin_dir`.
///
/// On [`Check::Fast`], if the installed server plist already names an alias
/// in `bin_dir` whose [`BuildId`] matches `program_build` (same inode, size
/// and mtime — the hard link `program_alias` creates), the plist bytes match
/// the re-rendered agent for that alias, and the server socket exists,
/// [`DeferredServer::is_current_fast`] confirms the agent is current without
/// reading/hashing `program` or touching `bin_dir`.
pub(crate) struct DeferredServer {
    pub(crate) domain: String,
    pub(crate) plist: PathBuf,
    pub(crate) lock: PathBuf,
    pub(crate) label: String,
    pub(crate) program: PathBuf,
    pub(crate) program_build: BuildId,
    pub(crate) bin_dir: PathBuf,
    pub(crate) caches: PathBuf,
    pub(crate) socket: SocketPath,
    pub(crate) idle_exit: Duration,
    pub(crate) token_file: Option<PathBuf>,
    pub(crate) tcp: Option<TcpListen>,
    pub(crate) stderr: PathBuf,
    pub(crate) timeouts: Timeouts,
}

impl DeferredServer {
    fn server_agent(&self, program: PathBuf, build: String) -> ServerAgent {
        ServerAgent {
            label: self.label.clone(),
            program,
            socket: self.socket.clone(),
            idle_exit: self.idle_exit,
            build,
            model_cache: None,
            token_file: self.token_file.clone(),
            tcp: self.tcp,
            stderr: self.stderr.clone(),
        }
    }

    /// Cheap warm-path check: confirms the installed server plist, its
    /// hard-linked alias and the server socket are current without hashing
    /// `program` or scanning `bin_dir`.
    pub(crate) fn is_current_fast(&self) -> Result<bool, InstallError> {
        if !self.socket.as_path().exists() {
            return Ok(false);
        }
        let Some(on_disk) = read_plist(&self.plist)? else {
            return Ok(false);
        };
        let Some(alias) = installed_server_alias(&on_disk, &self.bin_dir) else {
            return Ok(false);
        };
        if BuildId::of_file(&alias).ok() != Some(self.program_build) {
            return Ok(false);
        }
        let desired = self
            .server_agent(alias, self.program_build.to_string())
            .render()?;
        Ok(on_disk.as_slice() == desired.as_bytes())
    }

    /// Computes the binary's content-addressed alias, prunes stale aliases
    /// and their Core ML caches, and builds the concrete [`AgentConfig`].
    pub(crate) fn resolve(&self) -> Result<AgentConfig, InstallError> {
        let alias = program_alias(&self.bin_dir, &self.caches, &self.program)
            .map_err(|e| io_err("cannot create", &self.bin_dir, e))?;
        let build = BuildId::of_file(&alias)
            .map_err(|e| io_err("cannot read", &alias, e))?
            .to_string();
        Ok(AgentConfig {
            domain: self.domain.clone(),
            plist: self.plist.clone(),
            lock: self.lock.clone(),
            agent: Plist::Server(self.server_agent(alias, build)),
            timeouts: Timeouts {
                teardown: self.timeouts.teardown,
                socket: self.timeouts.socket,
            },
        })
    }
}

/// Resolves both per-user LaunchAgents from one lookup of `$HOME`, the login
/// directory, `UserPaths`, `server.toml` and `BuildId::of_file(&program)`,
/// deferring [`program_alias`] (binary hashing and `bin_dir` maintenance)
/// until the server agent actually needs installation or replacement.
pub(crate) fn user_agents(program: PathBuf) -> io::Result<(DeferredServer, AgentConfig)> {
    let user_home = home()?;
    let login = login_home()?;
    let paths = UserPaths::for_home(&user_home)?;
    let (daemon_label, server_label) = labels_for(&user_home, &login);
    let default_tcp = default_tcp_for(&user_home, &login);
    let server_config = ServerConfig::load(&paths.config.join("server.toml"), default_tcp)
        .map_err(io::Error::other)?;
    let program_build = BuildId::of_file(&program)?;
    let user_domain = domain();
    let lock = paths.state.join("install.lock");
    let daemon_socket = SocketPath::new(paths.runtime.join("daemon.sock"))?;
    let server_socket = SocketPath::new(paths.runtime.join("server.sock"))?;

    let server = DeferredServer {
        domain: user_domain.clone(),
        plist: user_home.join(format!("Library/LaunchAgents/{server_label}.plist")),
        lock: lock.clone(),
        label: server_label,
        program: program.clone(),
        program_build,
        bin_dir: paths.state.join("bin"),
        caches: login.join("Library/Caches"),
        socket: server_socket.clone(),
        idle_exit: SERVER_IDLE_EXIT,
        token_file: server_config.token_file,
        tcp: server_config.tcp,
        stderr: paths.logs.join("server.log"),
        timeouts: Timeouts {
            teardown: TEARDOWN_TIMEOUT,
            socket: SOCKET_TIMEOUT,
        },
    };
    let daemon = AgentConfig {
        domain: user_domain,
        plist: user_home.join(format!("Library/LaunchAgents/{daemon_label}.plist")),
        lock,
        agent: Plist::Daemon(LaunchAgent {
            label: daemon_label,
            build: program_build.to_string(),
            program,
            socket: daemon_socket,
            idle_exit: DAEMON_IDLE_EXIT,
            model_cache: None,
            state_dir: None,
            server_socket,
            stderr: paths.logs.join("daemon.log"),
        }),
        timeouts: Timeouts {
            teardown: TEARDOWN_TIMEOUT,
            socket: SOCKET_TIMEOUT,
        },
    };
    Ok((server, daemon))
}

/// Extracts the server executable alias from an installed server plist if it
/// lives directly under `bin_dir` and has the `search-<16 hex>` name shape
/// produced by [`server_program_name`].
fn installed_server_alias(plist: &[u8], bin_dir: &Path) -> Option<PathBuf> {
    const PREFIX: &str = "<key>ProgramArguments</key>\n\t<array>\n\t\t<string>";
    const SUFFIX: &str = "</string>\n\t\t<string>--server</string>";
    let text = std::str::from_utf8(plist).ok()?;
    let after = text.split_once(PREFIX)?.1;
    let raw = after.split_once(SUFFIX)?.0;
    let alias = PathBuf::from(unescape_html(raw));
    if alias.parent() != Some(bin_dir) {
        return None;
    }
    let hex = alias.file_name()?.to_str()?.strip_prefix("search-")?;
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    Some(alias)
}

/// Reverses askama's `escape = "html"` entity encoding in a single pass so a
/// re-rendered plist byte-compares identically even when a path contains XML
/// special characters.
fn unescape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let decoded = [
            ("&#34;", '"'),
            ("&#38;", '&'),
            ("&#39;", '\''),
            ("&#60;", '<'),
            ("&#62;", '>'),
            ("&amp;", '&'),
            ("&lt;", '<'),
            ("&gt;", '>'),
            ("&quot;", '"'),
            ("&apos;", '\''),
            ("&#x27;", '\''),
        ]
        .into_iter()
        .find_map(|(entity, ch)| rest.strip_prefix(entity).map(|tail| (ch, tail)));
        if let Some((ch, tail)) = decoded {
            out.push(ch);
            rest = tail;
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

/// The executable name the server agent runs under: `search-` plus a
/// stable hex of the binary's content. Core ML's e5rt compile cache
/// lives under `~/Library/Caches/<process name>`, so a per-build name
/// gives every build its own compiled-bundles cache — a different
/// `search` binary, another release or a dev build, can no longer evict
/// this one's ANE bundles — and, being a function of the content alone,
/// every copy of one build shares that cache wherever it is installed.
fn server_program_name(program: &Path) -> io::Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(std::fs::File::open(program)?)?;
    // The first 8 bytes of the digest: the name must stay within the e5rt
    // process-name budget.
    let prefix = hasher.finalize().as_bytes()[..8]
        .try_into()
        .expect("8 bytes of a 32-byte digest");
    Ok(format!("search-{:016x}", u64::from_be_bytes(prefix)))
}

/// The program the server agent execs: an alias for `program` under
/// `bin_dir`, named by [`server_program_name`] of `program`.
/// The alias is a hard link so the alias and `program` share one
/// [`BuildId`]; where hard links cannot cross filesystems the binary is
/// copied and the `--build` identity is taken from the alias itself.
/// Aliases of other builds are removed, each with the Core ML compile
/// cache `caches` holds under the alias's name.
fn program_alias(bin_dir: &Path, caches: &Path, program: &Path) -> io::Result<PathBuf> {
    use std::os::unix::fs::MetadataExt;

    const EXDEV: i32 = 18;

    let build = BuildId::of_file(program)?;
    let alias = bin_dir.join(server_program_name(program)?);
    std::fs::create_dir_all(bin_dir)?;
    let current = std::fs::metadata(&alias)
        .map(|meta| meta.dev() == build.dev && meta.ino() == build.ino)
        .unwrap_or(false);
    if !current {
        match std::fs::remove_file(&alias) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            result => result?,
        }
        match std::fs::hard_link(program, &alias) {
            Ok(()) => {}
            Err(error) if error.raw_os_error() == Some(EXDEV) => {
                std::fs::copy(program, &alias)?;
            }
            result => result?,
        }
    }
    let name = alias.file_name().expect("the alias has a file name");
    for entry in std::fs::read_dir(bin_dir)? {
        let entry = entry?;
        if entry.file_name() != name && entry.file_name().to_string_lossy().starts_with("search-") {
            std::fs::remove_file(entry.path())?;
            match std::fs::remove_dir_all(caches.join(entry.file_name())) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                result => result?,
            }
        }
    }
    Ok(alias)
}

/// The `launchctl` operations the install flow needs. Production runs
/// `/bin/launchctl` ([`SystemLaunchctl`]); tests pass a fake.
pub trait Launchctl {
    /// `launchctl print <service>`: `None` when launchd does not know the
    /// service.
    fn service(&mut self, service: &str) -> Result<Option<Service>, LaunchctlError>;
    /// `launchctl print <domain>`: the labels of the services loaded in
    /// the domain.
    fn labels(&mut self, domain: &str) -> Result<Vec<String>, LaunchctlError>;
    /// `launchctl bootout <service>`.
    fn bootout(&mut self, service: &str) -> Result<(), LaunchctlError>;
    /// `launchctl bootstrap <domain> <plist>`.
    fn bootstrap(&mut self, domain: &str, plist: &Path) -> Result<(), LaunchctlError>;
}

/// What `launchctl print` says about a service.
pub struct Service {
    /// The running process's pid; `None` when the job is loaded but no
    /// process runs (a socket-activated agent between runs).
    pub pid: Option<u32>,
    /// The plist launchd loaded the service from (`path = `); `None` for
    /// a service launchd reports no file for.
    pub path: Option<PathBuf>,
}

impl Service {
    /// The service `launchctl print <service>` printed as `stdout`.
    fn parse(stdout: &str) -> Self {
        // The service's own attributes sit one tab deep; the same keys
        // recur deeper in nested blocks (sockets, endpoints).
        let attribute = |key: &str| {
            stdout
                .lines()
                .find_map(|line| line.strip_prefix('\t')?.strip_prefix(key))
                .map(str::trim)
        };
        Self {
            pid: attribute("pid = ").map(|value| {
                value
                    .parse::<u32>()
                    .expect("`launchctl print`'s pid parses")
            }),
            path: attribute("path = ").map(PathBuf::from),
        }
    }
}

/// The labels in the `services = { ... }` block of `launchctl print
/// <domain>`'s `stdout`: one `<pid> <last exit status> <label>` row per
/// service.
fn parse_labels(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .skip_while(|line| *line != "\tservices = {")
        .skip(1)
        .take_while(|line| *line != "\t}")
        .map(|row| {
            row.split_whitespace()
                .nth(2)
                .unwrap_or_else(|| panic!("`launchctl print`'s service row {row:?} has no label"))
                .to_owned()
        })
        .collect()
}

/// `/bin/launchctl` itself.
pub struct SystemLaunchctl;

impl SystemLaunchctl {
    /// Runs `launchctl <args>` and returns its output plus the argument
    /// list as it appears in error messages.
    fn run(args: &[&OsStr]) -> Result<(std::process::Output, String), LaunchctlError> {
        let display = args
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(" ");
        std::process::Command::new("/bin/launchctl")
            .args(args)
            .output()
            .map(|output| (output, display.clone()))
            .map_err(|source| LaunchctlError::Spawn {
                args: display,
                source,
            })
    }

    /// A nonzero exit keeps launchctl's own stderr verbatim, trimmed.
    fn failed(args: String, output: std::process::Output) -> LaunchctlError {
        LaunchctlError::Failed {
            args,
            status: output.status,
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        }
    }
}

impl Launchctl for SystemLaunchctl {
    fn service(&mut self, service: &str) -> Result<Option<Service>, LaunchctlError> {
        let (output, args) = Self::run(&[OsStr::new("print"), OsStr::new(service)])?;
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            return Ok(Some(Service::parse(&stdout)));
        }
        // Exit 113 is "Could not find service".
        if output.status.code() == Some(113) {
            return Ok(None);
        }
        Err(Self::failed(args, output))
    }

    fn labels(&mut self, domain: &str) -> Result<Vec<String>, LaunchctlError> {
        let (output, args) = Self::run(&[OsStr::new("print"), OsStr::new(domain)])?;
        if output.status.success() {
            Ok(parse_labels(&String::from_utf8_lossy(&output.stdout)))
        } else {
            Err(Self::failed(args, output))
        }
    }

    fn bootout(&mut self, service: &str) -> Result<(), LaunchctlError> {
        let (output, args) = Self::run(&[OsStr::new("bootout"), OsStr::new(service)])?;
        if output.status.success() {
            Ok(())
        } else {
            Err(Self::failed(args, output))
        }
    }

    fn bootstrap(&mut self, domain: &str, plist: &Path) -> Result<(), LaunchctlError> {
        let (output, args) = Self::run(&[
            OsStr::new("bootstrap"),
            OsStr::new(domain),
            plist.as_os_str(),
        ])?;
        if output.status.success() {
            Ok(())
        } else {
            Err(Self::failed(args, output))
        }
    }
}

/// A `launchctl` invocation's failure.
#[derive(Debug, thiserror::Error)]
pub enum LaunchctlError {
    /// `launchctl` could not be spawned at all.
    #[error("could not run `launchctl {args}`: {source}")]
    Spawn {
        /// The argument list, space-joined.
        args: String,
        /// The spawn error.
        source: io::Error,
    },
    /// `launchctl` ran and exited nonzero, stderr verbatim.
    #[error("`launchctl {args}` exited with {status}: {stderr}")]
    Failed {
        /// The argument list, space-joined.
        args: String,
        /// The exit status.
        status: ExitStatus,
        /// What launchd said, trimmed.
        stderr: String,
    },
}

/// How sure [`ensure_agent`] must be before doing nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    /// The plist matches and the socket file exists — no `launchctl` call.
    Fast,
    /// Ask launchd itself whether the service is loaded.
    Verify,
}

/// What [`ensure_agent`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agent {
    /// Already current; nothing was touched.
    Current,
    /// The agent was not installed; it is now.
    Installed,
    /// An existing agent was replaced.
    Replaced(Reason),
}

/// Why an existing agent was replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The rendered plist differs from the installed one — a moved binary
    /// or any other changed input.
    PlistChanged,
    /// The plist is current but launchd does not have the service loaded,
    /// or the socket file is missing.
    NotRunning,
}

impl std::fmt::Display for Reason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PlistChanged => f.write_str("plist changed"),
            Self::NotRunning => f.write_str("not running"),
        }
    }
}

/// A failure of [`ensure_agent`].
#[derive(Debug, thiserror::Error)]
pub enum InstallError {
    /// A filesystem step failed; `what` names the step and `path` names
    /// the file.
    #[error("{what} {path}: {source}")]
    Io {
        /// The failed step: `"cannot create"`, `"cannot write"`,
        /// `"cannot lock"`, `"cannot read"`, `"cannot remove"` or
        /// `"cannot watch"`.
        what: &'static str,
        /// The file the step was working on (the watched process's
        /// `pid <n>` stands in for a path on the exit watch).
        path: PathBuf,
        /// The underlying error.
        source: io::Error,
    },
    /// The plist template did not render.
    #[error("could not render the launch agent plist: {0}")]
    Render(#[from] askama::Error),
    /// A `launchctl` call failed.
    #[error(transparent)]
    Launchctl(#[from] LaunchctlError),
    /// The booted-out daemon did not exit in time.
    #[error("the old daemon (pid {pid}) did not exit within {after:?} of `launchctl bootout`")]
    Teardown {
        /// The daemon's pid.
        pid: u32,
        /// How long the exit was awaited.
        after: Duration,
    },
    /// `bootstrap` succeeded but launchd did not bind the socket in time.
    #[error("launchd did not create {path} within {after:?} of `launchctl bootstrap`")]
    Socket {
        /// The awaited socket path.
        path: PathBuf,
        /// How long it was awaited.
        after: Duration,
    },
}

/// The plist file's contents: `None` when absent, an [`InstallError::Io`]
/// on a real read failure.
fn read_plist(path: &Path) -> Result<Option<Vec<u8>>, InstallError> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(InstallError::Io {
            what: "cannot read",
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn io_err(what: &'static str, path: impl Into<PathBuf>, source: io::Error) -> InstallError {
    InstallError::Io {
        what,
        path: path.into(),
        source,
    }
}

fn create_dir(dir: &Path) -> Result<(), InstallError> {
    std::fs::create_dir_all(dir).map_err(|e| io_err("cannot create", dir, e))
}

/// Makes launchd's state match `config`, installing or replacing the
/// agent as needed. Synchronous: every step is a short filesystem call, a
/// `launchctl` process or a kernel wait.
pub fn ensure_agent<L: Launchctl>(
    config: &AgentConfig,
    launchctl: &mut L,
    check: Check,
) -> Result<Agent, InstallError> {
    let desired = config.agent.render()?;

    // The fast path trusts "plist current and socket file present" so a
    // warm search spawns no `launchctl` at all.
    if matches!(check, Check::Fast)
        && read_plist(&config.plist)?.as_deref() == Some(desired.as_bytes())
        && config.agent.socket().exists()
    {
        return Ok(Agent::Current);
    }

    // The lock serializes the steps below; it is held until this function
    // returns, through bootout, bootstrap and the socket wait.
    let lock_dir = config.lock.parent().expect("the lock path has a parent");
    create_dir(lock_dir)?;
    let lock = std::fs::File::options()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&config.lock)
        .map_err(|e| io_err("cannot create", &config.lock, e))?;
    lock.lock()
        .map_err(|e| io_err("cannot lock", &config.lock, e))?;

    // Re-read under the lock: another process may have installed while
    // this one waited for it.
    let state = launchctl.service(&config.service())?;
    let on_disk = read_plist(&config.plist)?;
    if on_disk.as_deref() == Some(desired.as_bytes())
        && state.is_some()
        && config.agent.socket().exists()
    {
        return Ok(Agent::Current);
    }

    let outcome = if on_disk.is_none() && state.is_none() {
        Agent::Installed
    } else if on_disk.as_deref() != Some(desired.as_bytes()) {
        Agent::Replaced(Reason::PlistChanged)
    } else {
        Agent::Replaced(Reason::NotRunning)
    };

    // Tear down a loaded agent. `bootout` returns before launchd finishes:
    // the slow part is the daemon's own SIGTERM shutdown, so when the
    // service has a process its exit is the event that ends it. With no
    // process there is nothing asynchronous left and `bootstrap` can
    // follow `bootout` directly.
    if let Some(Service { pid, .. }) = state {
        let exit = pid
            .map(|pid| {
                ExitWatch::register(pid)
                    .map_err(|e| io_err("cannot watch", PathBuf::from(format!("pid {pid}")), e))
            })
            .transpose()?;
        launchctl.bootout(&config.service())?;
        if let (Some(exit), Some(pid)) = (exit, pid)
            && !exit.wait(config.timeouts.teardown)
        {
            return Err(InstallError::Teardown {
                pid,
                after: config.timeouts.teardown,
            });
        }
    }

    let plist_dir = config.plist.parent().expect("the plist path has a parent");
    let socket_dir = config
        .agent
        .socket()
        .parent()
        .expect("the socket path has a parent")
        .to_path_buf();
    let log_dir = config
        .agent
        .stderr()
        .parent()
        .expect("the log path has a parent")
        .to_path_buf();
    // `~/Library/LaunchAgents` may not exist on a fresh account, and
    // launchd does not create the `StandardErrorPath` directory — without
    // it the daemon starts with no log.
    create_dir(plist_dir)?;
    create_dir(&socket_dir)?;
    create_dir(&log_dir)?;

    // With the agent unloaded under the lock nothing owns the socket; a
    // stale file would satisfy the wait below before launchd binds.
    match std::fs::remove_file(config.agent.socket()) {
        Ok(()) => {}
        Err(source) if source.kind() == io::ErrorKind::NotFound => {}
        Err(source) => return Err(io_err("cannot remove", config.agent.socket(), source)),
    }

    // Atomic: `NamedTempFile` lands the plist at its path only once fully
    // written. launchd ignores non-`.plist` names, so the temp file is
    // harmless mid-write.
    let mut tmp = tempfile::NamedTempFile::new_in(plist_dir)
        .map_err(|e| io_err("cannot create", plist_dir, e))?;
    tmp.write_all(desired.as_bytes())
        .map_err(|e| io_err("cannot write", &config.plist, e))?;
    tmp.persist(&config.plist)
        .map_err(|e| io_err("cannot write", &config.plist, e.error))?;

    // Registered before `bootstrap` so the socket's creation — which
    // launchd performs asynchronously — cannot be missed.
    let watch =
        DirWatch::register(&socket_dir).map_err(|e| io_err("cannot watch", &socket_dir, e))?;
    launchctl.bootstrap(&config.domain, &config.plist)?;
    if !watch.wait_for(config.agent.socket(), config.timeouts.socket) {
        return Err(InstallError::Socket {
            path: config.agent.socket().to_path_buf(),
            after: config.timeouts.socket,
        });
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::MetadataExt;

    use super::*;

    /// Captured from `launchctl print user/501/com.apple.trustd.agent`,
    /// trimmed; the nested `path` and `pid` are a socket block's.
    const SERVICE_PRINT: &str = "user/501/com.apple.trustd.agent = {
\tactive count = 2
\tpath = /System/Library/LaunchAgents/com.apple.trustd.agent.plist
\ttype = LaunchAgent
\tstate = running

\tprogram = /usr/libexec/trustd
\tsockets = {
\t\t\"x\" = {
\t\t\tpath = /var/run/not-the-plist
\t\t\tpid = 1
\t\t}
\t}

\tdomain = user/501
\tpid = 963
\tproperties = supports transactions
}
";

    /// Captured from `launchctl print user/501`, trimmed to its sections'
    /// shape.
    const DOMAIN_PRINT: &str = "user/501 = {
\ttype = user
\thandle = 501

\tservices = {
\t\t   35704      - \tcom.apple.CoreSimulator.SimulatorTrampoline
\t\t       0      - \tcom.apple.DistributionKit.DistributionHelper
\t\t   32094      0 \tcom.apple.iCloudHelper
\t\t       0      - \tcom.github.may-agent.repo-search.h-0123456789abcdef
\t}

\tunmanaged processes = {
\t}

\tdisabled services = {
\t\t\"com.apple.other\" => disabled
\t}
}
";

    #[test]
    fn a_service_print_gives_the_pid_and_the_plist_path() {
        let service = Service::parse(SERVICE_PRINT);
        assert_eq!(service.pid, Some(963));
        assert_eq!(
            service.path.as_deref(),
            Some(Path::new(
                "/System/Library/LaunchAgents/com.apple.trustd.agent.plist"
            ))
        );
    }

    #[test]
    fn a_service_print_without_a_process_or_file_has_neither() {
        let service = Service::parse("user/501/x = {\n\tstate = not running\n}\n");
        assert_eq!(service.pid, None);
        assert_eq!(service.path, None);
    }

    #[test]
    fn a_domain_print_lists_the_loaded_labels() {
        assert_eq!(
            parse_labels(DOMAIN_PRINT),
            [
                "com.apple.CoreSimulator.SimulatorTrampoline",
                "com.apple.DistributionKit.DistributionHelper",
                "com.apple.iCloudHelper",
                "com.github.may-agent.repo-search.h-0123456789abcdef",
            ]
        );
    }

    #[test]
    fn a_domain_print_without_services_lists_none() {
        assert!(parse_labels("user/501 = {\n\tservices = {\n\t}\n}\n").is_empty());
    }

    #[test]
    fn the_server_program_name_is_a_function_of_the_content() {
        let tmp = tempfile::tempdir().expect("a tempdir");
        let write = |name: &str, content: &[u8]| {
            let path = tmp.path().join(name);
            std::fs::write(&path, content).expect("the program writes");
            path
        };
        let one = server_program_name(&write("one", b"build one")).expect("hashes");
        assert_eq!(
            one,
            server_program_name(&write("copy", b"build one")).expect("hashes"),
            "a copy of one binary at another path is one build"
        );
        assert_ne!(
            one,
            server_program_name(&write("two", b"build two")).expect("hashes"),
            "another binary is another build"
        );
        assert!(one.starts_with("search-"));
        assert!(one.len() <= 24, "{one} is longer than the e5rt name budget");
    }

    #[test]
    fn replacing_an_alias_removes_the_replaced_builds_cache() {
        let tmp = tempfile::tempdir().expect("a tempdir");
        let bin_dir = tmp.path().join("bin");
        let caches = tmp.path().join("Caches");
        let program = tmp.path().join("search");
        std::fs::write(&program, b"build one").expect("the program writes");
        let cache_of = |alias: &Path| caches.join(alias.file_name().expect("a file name"));
        let compile = |alias: &Path| {
            let dir = cache_of(alias);
            std::fs::create_dir_all(dir.join("e5rt")).expect("the cache creates");
            std::fs::write(dir.join("e5rt/bundle"), b"compiled").expect("the cache fills");
        };

        let old = program_alias(&bin_dir, &caches, &program).expect("the alias links");
        let unrelated = caches.join("repo-search");
        std::fs::create_dir_all(&unrelated).expect("the unrelated cache creates");
        program_alias(&bin_dir, &caches, &program).expect("a missing cache is no error");
        compile(&old);

        // The same content at a new path keeps the alias name and its cache.
        let copy = tmp.path().join("search-copy");
        std::fs::copy(&program, &copy).expect("the copy writes");
        let same = program_alias(&bin_dir, &caches, &copy).expect("the copy links");
        assert_eq!(same, old);
        assert!(cache_of(&same).join("e5rt/bundle").exists());

        let next = tmp.path().join("search-new");
        std::fs::write(&next, b"build two").expect("the next build writes");
        let current = program_alias(&bin_dir, &caches, &next).expect("the next alias links");
        compile(&current);
        assert!(!old.exists(), "the replaced alias is removed");
        assert!(!cache_of(&old).exists(), "the replaced build's cache goes");
        assert!(
            cache_of(&current).exists(),
            "the current build's cache stays"
        );
        assert!(unrelated.exists(), "a cache of no alias stays");
    }

    #[test]
    fn the_program_alias_links_the_build_and_prunes_older_ones() {
        let tmp = tempfile::tempdir().expect("a tempdir");
        let bin_dir = tmp.path().join("bin");
        let program = tmp.path().join("search");
        std::fs::write(&program, b"build one").expect("the program writes");

        let caches = tmp.path().join("Caches");

        let alias = program_alias(&bin_dir, &caches, &program).expect("the alias links");
        assert_eq!(
            alias.file_name().and_then(|n| n.to_str()),
            Some(server_program_name(&program).unwrap().as_str())
        );
        assert_eq!(
            std::fs::metadata(&alias).unwrap().ino(),
            std::fs::metadata(&program).unwrap().ino(),
            "the alias shares the program's inode"
        );
        assert_eq!(
            program_alias(&bin_dir, &caches, &program).expect("the alias is idempotent"),
            alias
        );

        let next = tmp.path().join("search-new");
        std::fs::write(&next, b"build two").expect("the next build writes");
        let other = program_alias(&bin_dir, &caches, &next).expect("the next alias links");
        assert_ne!(other, alias);
        assert!(!alias.exists(), "the old build's alias is removed");
        assert_eq!(
            std::fs::metadata(&other).unwrap().ino(),
            std::fs::metadata(&next).unwrap().ino()
        );
    }

    #[test]
    fn the_alias_lands_in_the_rendered_agent() {
        let tmp = tempfile::tempdir().expect("a tempdir");
        let program = tmp.path().join("search");
        std::fs::write(&program, b"a build").expect("the program writes");
        let alias = program_alias(
            &tmp.path().join("bin"),
            &tmp.path().join("Caches"),
            &program,
        )
        .expect("links");
        let agent = ServerAgent {
            label: "test".to_owned(),
            build: BuildId::of_file(&alias).unwrap().to_string(),
            program: alias.clone(),
            socket: super::super::paths::SocketPath::new(tmp.path().join("server.sock")).unwrap(),
            idle_exit: SERVER_IDLE_EXIT,
            model_cache: None,
            token_file: None,
            tcp: Some(super::super::launchd::TcpListen::DEFAULT),
            stderr: tmp.path().join("server.log"),
        };
        let plist = agent.render().expect("the plist renders");
        assert!(
            plist.contains(&format!("<string>{}</string>", alias.display())),
            "ProgramArguments[0] is not the alias:\n{plist}"
        );
    }

    /// A binary replaced at the same path, by renaming a new file over
    /// it as installers do, renders another daemon agent: `ensure_agent`
    /// replaces the daemon as it does the server.
    #[test]
    fn a_replaced_program_changes_the_daemon_agent() {
        let tmp = tempfile::tempdir().expect("a tempdir");
        let program = tmp.path().join("search");
        std::fs::write(&program, b"build one").expect("the program writes");
        let render = |program: &Path| {
            AgentConfig::user(program.to_path_buf())
                .expect("the user agent resolves")
                .agent
                .render()
                .expect("the plist renders")
        };
        let before = render(&program);
        assert!(
            before.contains(&format!(
                "<string>--build</string>\n\t\t<string>{}</string>",
                BuildId::of_file(&program).unwrap()
            )),
            "the daemon agent does not name the program's build:\n{before}"
        );

        let next = tmp.path().join("search-new");
        std::fs::write(&next, b"build two").expect("the next build writes");
        std::fs::rename(&next, &program).expect("the next build renames");
        assert_ne!(before, render(&program));
    }

    #[test]
    fn deferred_server_fast_check_skips_hashing_when_current_and_detects_changes() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().expect("a tempdir");
        // Include XML-special characters in the bin dir to exercise entity round-tripping.
        let bin_dir = tmp.path().join("bin & 'aliases'");
        let caches = tmp.path().join("Caches");
        let plist = tmp.path().join("server.plist");
        let socket = SocketPath::new(tmp.path().join("server.sock")).unwrap();
        let program = tmp.path().join("search");
        std::fs::write(&program, b"build one").expect("the program writes");
        std::fs::write(socket.as_path(), b"").expect("the socket placeholder writes");

        let make_deferred = |program: &Path, tcp: Option<TcpListen>| DeferredServer {
            domain: "user/501".to_owned(),
            plist: plist.clone(),
            lock: tmp.path().join("install.lock"),
            label: "com.github.may-agent.repo-search.server.test".to_owned(),
            program: program.to_path_buf(),
            program_build: BuildId::of_file(program).expect("stats program"),
            bin_dir: bin_dir.clone(),
            caches: caches.clone(),
            socket: socket.clone(),
            idle_exit: SERVER_IDLE_EXIT,
            token_file: None,
            tcp,
            stderr: tmp.path().join("server.log"),
            timeouts: Timeouts {
                teardown: TEARDOWN_TIMEOUT,
                socket: SOCKET_TIMEOUT,
            },
        };

        // Before install, the fast check misses.
        let deferred = make_deferred(&program, Some(TcpListen::DEFAULT));
        assert!(
            !deferred.is_current_fast().expect("fast check runs"),
            "missing plist misses fast check"
        );

        // Resolve creates the alias and we persist the rendered plist.
        let resolved = deferred.resolve().expect("resolves");
        std::fs::write(&plist, resolved.agent.render().expect("renders")).expect("writes plist");

        // Make `program` unreadable (mode 0o000): `stat` still succeeds, so
        // `is_current_fast` must succeed without ever opening or hashing `program`!
        let mut perms = std::fs::metadata(&program).unwrap().permissions();
        perms.set_mode(0o000);
        std::fs::set_permissions(&program, perms).expect("chmod 000");

        let warm = make_deferred(&program, Some(TcpListen::DEFAULT));
        let fast_ok = warm.is_current_fast().expect("warm fast check succeeds");
        // Restore permissions before assertions so tempdir cleanup always works.
        let mut restore = std::fs::metadata(&program).unwrap().permissions();
        restore.set_mode(0o644);
        std::fs::set_permissions(&program, restore).expect("chmod 644");
        assert!(
            fast_ok,
            "warm fast check hits without opening/hashing program"
        );

        // Changing server.toml (e.g. disabling TCP) misses the fast check.
        assert!(
            !make_deferred(&program, None)
                .is_current_fast()
                .expect("fast check runs"),
            "config change misses fast check"
        );

        // Replacing the binary at the same path misses the fast check.
        let next = tmp.path().join("search-new");
        std::fs::write(&next, b"build two").expect("writes next build");
        std::fs::rename(&next, &program).expect("renames over program");
        assert!(
            !make_deferred(&program, Some(TcpListen::DEFAULT))
                .is_current_fast()
                .expect("fast check runs"),
            "replaced binary misses fast check"
        );

        // Removing the socket misses the fast check.
        let resolved2 = make_deferred(&program, Some(TcpListen::DEFAULT))
            .resolve()
            .expect("resolves replacement");
        std::fs::write(&plist, resolved2.agent.render().expect("renders")).expect("writes plist");
        std::fs::remove_file(socket.as_path()).expect("removes socket");
        assert!(
            !make_deferred(&program, Some(TcpListen::DEFAULT))
                .is_current_fast()
                .expect("fast check runs"),
            "missing socket misses fast check"
        );
    }
}
