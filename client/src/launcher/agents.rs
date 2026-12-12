//! The launchd implementation of [`Launcher`].

use std::io;
use std::path::{Path, PathBuf};

use super::install::{
    Agent, AgentConfig, Check, DeferredServer, InstallError, Launchctl, SystemLaunchctl,
    ensure_agent, user_agents,
};
use super::{Launcher, Report};
use crate::client::ClientError;

/// The launchd agents of a macOS user: the embedding server's and the
/// daemon's, kept current through `launchctl`.
pub struct LaunchdAgents<L: Launchctl> {
    /// Taken for the duration of an install step, which runs off the
    /// executor and hands the parts back.
    parts: Option<Parts<L>>,
}

/// The embedding server's agent specification: either already resolved (as
/// passed to [`LaunchdAgents::new`], or once a deferred spec has resolved)
/// or deferred so warm [`Check::Fast`] checks avoid hashing the binary.
enum ServerAgentSpec {
    Resolved(AgentConfig),
    Deferred(DeferredServer),
}

impl ServerAgentSpec {
    fn plist(&self) -> &Path {
        match self {
            Self::Resolved(config) => &config.plist,
            Self::Deferred(deferred) => &deferred.plist,
        }
    }

    fn ensure<L: Launchctl>(
        &mut self,
        launchctl: &mut L,
        check: Check,
    ) -> Result<Agent, InstallError> {
        match self {
            Self::Resolved(config) => ensure_agent(config, launchctl, check),
            Self::Deferred(deferred) => {
                if matches!(check, Check::Fast) && deferred.is_current_fast()? {
                    return Ok(Agent::Current);
                }
                let resolved = deferred.resolve()?;
                let outcome = ensure_agent(&resolved, launchctl, check);
                *self = Self::Resolved(resolved);
                outcome
            }
        }
    }
}

struct Parts<L> {
    /// The embedding server's agent, ensured before the daemon's.
    server_agent: ServerAgentSpec,
    /// The daemon agent the client keeps current.
    agent: AgentConfig,
    /// The `launchctl` implementation.
    launchctl: L,
}

impl LaunchdAgents<SystemLaunchctl> {
    /// The invoking user's agents for the `search` at `program`: the
    /// embedding server's and the daemon's, installed through
    /// `/bin/launchctl`.
    ///
    /// # Errors
    ///
    /// When the user's paths do not resolve, `server.toml` is invalid or
    /// `program` cannot be stat'ed.
    pub fn user(program: PathBuf) -> io::Result<Self> {
        let (server_agent, agent) = user_agents(program)?;
        Ok(Self {
            parts: Some(Parts {
                server_agent: ServerAgentSpec::Deferred(server_agent),
                agent,
                launchctl: SystemLaunchctl,
            }),
        })
    }
}

impl<L: Launchctl> LaunchdAgents<L> {
    /// The agents, installed through `launchctl`.
    pub fn new(server_agent: AgentConfig, agent: AgentConfig, launchctl: L) -> Self {
        Self {
            parts: Some(Parts {
                server_agent: ServerAgentSpec::Resolved(server_agent),
                agent,
                launchctl,
            }),
        }
    }

    fn parts(&self) -> &Parts<L> {
        self.parts.as_ref().expect("no install step is in flight")
    }
}

impl<L: Launchctl + Send + 'static> LaunchdAgents<L> {
    /// Runs `ensure_agent` for both agents off the executor (flock,
    /// launchctl, kqueue) and reports what it did.
    async fn ensure(&mut self, check: Check) -> Report {
        let parts = self.parts.take().expect("no install step is in flight");
        let (parts, server, daemon) = tokio::task::spawn_blocking(move || {
            let Parts {
                mut server_agent,
                agent,
                mut launchctl,
            } = parts;
            // The server agent first, then the daemon's — sequentially, so
            // the shared install lock serializes the two agents' steps.
            let server = server_agent.ensure(&mut launchctl, check);
            let daemon = ensure_agent(&agent, &mut launchctl, check);
            (
                Parts {
                    server_agent,
                    agent,
                    launchctl,
                },
                server,
                daemon,
            )
        })
        .await
        .expect("the install thread does not panic");
        let report = report_both([
            (server, parts.server_agent.plist()),
            (daemon, parts.agent.plist.as_path()),
        ]);
        self.parts = Some(parts);
        report
    }
}

impl<L: Launchctl + Send + 'static> Launcher for LaunchdAgents<L> {
    fn socket(&self) -> &Path {
        self.parts().agent.agent.socket()
    }

    fn log(&self) -> &Path {
        self.parts().agent.agent.stderr()
    }

    async fn prepare(&mut self) -> Report {
        self.ensure(Check::Fast).await
    }

    /// A refused or missing socket after `Check::Fast` means the trust was
    /// wrong: `Check::Verify` asks launchd itself.
    fn recoverable(&self, error: &ClientError) -> bool {
        matches!(
            error,
            ClientError::Connect(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                )
        )
    }

    async fn recover(&mut self) -> Report {
        self.ensure(Check::Verify).await
    }
}

/// The server agent's then the daemon agent's `ensure` outcome as one
/// report, ending at the first error.
fn report_both(outcomes: [(Result<Agent, InstallError>, &Path); 2]) -> Report {
    let mut report = Report::default();
    for (outcome, plist) in outcomes {
        match outcome {
            Ok(outcome) => report.notes.extend(announcement(outcome, plist)),
            Err(error) => {
                report.error = Some(error.to_string());
                break;
            }
        }
    }
    report
}

/// The `installed`/`replaced` stderr line an install outcome reports —
/// written on a TTY or not.
fn announcement(outcome: Agent, plist: &Path) -> Option<String> {
    match outcome {
        Agent::Current => None,
        Agent::Installed => Some(format!("installed launch agent {}", plist.display())),
        Agent::Replaced(reason) => Some(format!(
            "replaced launch agent {} ({reason})",
            plist.display()
        )),
    }
}
