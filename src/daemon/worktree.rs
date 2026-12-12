//! The per-worktree owner task.
//!
//! One task per worktree handles its inbox one message at a time, which the
//! `Retriever`'s `&mut` search requires. It owns the index, the retriever
//! built on [`AneHandle`], the last barrier's report, the FSEvents watcher,
//! the HEAD commit and the index phase, and runs the freshness barrier,
//! whose changes its feeder orders into the scheduler. Its spawned
//! `index --wait` tasks and its feeder read off its books by asking it.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::wire::{ToCore, ToWire};
use repo_search_core::reconcile::{Counts, PendingChunk, Reconciled, Reconciler, Report, Skipped};
use repo_search_core::search::{self, EmbedService, Reconciliation, Retriever};
use repo_search_core::store::{self, ContentHash, Index, Phase, Side, VectorCache};
use repo_search_core::{CHUNKER_FINGERPRINT, QueryTask, StateDir, TokenCounter, UnitVector};
use tokio::sync::{mpsc, oneshot, watch};

use repo_search_client::protocol::{
    Answer, ErrorKind, ErrorReport, Event, Final, Format, IndexStatus, ModelStatus, Progress,
    QueryStats, SearchRequest, StatusReport,
};

use super::counter::Tokens;
use super::coverage::{self, Ask, AskError, Asker};
use super::feed::{self, Feed, FeedMsg, FeederConfig};
use super::link::{Embedding, EmbeddingState};
use super::registry::RegistryHandle;
use super::scheduler::{
    DocumentsJob, EmbedError, IndexClass, QueriesJob, QueryJob, RepoId, SchedulerHandle,
    SchedulerMsg, Stage1Done, WorktreeId,
};
use super::server::ServerClient;
use super::spelling;
use super::watch::{WatchMsg, Watcher};
use super::writer::WriterHandle;

/// `index --wait` coverage frames are sent at most this often.
const COVERAGE_INTERVAL: Duration = Duration::from_millis(250);

/// The owner's inbox: one message per connection's request.
#[derive(Debug)]
pub enum OwnerMsg {
    /// A `search` request.
    Search {
        /// The wire request.
        request: SearchRequest,
        /// Progress and the closing `Final` go here.
        events: mpsc::Sender<Event>,
    },
    /// An `index` request.
    Index {
        /// Whether to wait for full vector coverage.
        wait: bool,
        /// Events sink.
        events: mpsc::Sender<Event>,
    },
    /// A `status` request; never creates the index file.
    Status {
        /// Events sink.
        events: mpsc::Sender<Event>,
    },
}

impl OwnerMsg {
    fn events(&self) -> mpsc::Sender<Event> {
        match self {
            Self::Search { events, .. } | Self::Index { events, .. } | Self::Status { events } => {
                events.clone()
            }
        }
    }
}

/// Everything the registry hands a new owner.
pub struct OwnerConfig<T: Tokens> {
    /// The daemon's state root: the worktree's index lives under it.
    pub state: StateDir,
    /// The scheduler's worktree id.
    pub id: WorktreeId,
    /// Canonical worktree root.
    pub root: PathBuf,
    /// The repository's canonical git common dir.
    pub common_dir: PathBuf,
    /// The worktree's git dir (`--absolute-git-dir`).
    pub git_dir: PathBuf,
    /// The scheduler's repository id.
    pub repo: RepoId,
    /// The model-id vectors are stored under; known before the model loads.
    pub model_id: String,
    /// The model readiness watch.
    pub model: watch::Receiver<EmbeddingState<T>>,
    /// The registry, for the shared cache and writer, `DaemonStatus`'s
    /// worktree count, and `Forget`.
    pub registry: RegistryHandle,
    /// Daemon start, for `DaemonStatus::uptime_s`.
    pub started: Instant,
    /// Set when the daemon begins shutdown.
    pub stopping: watch::Receiver<bool>,
    /// The embedding server's client: `GET /status` carries its GPU
    /// report, before and after the link reaches Ready.
    pub server: Arc<ServerClient>,
    /// The longest a search waits for a reconcile pass (see
    /// [`Owner::barrier_and_retrieve`]).
    pub reconcile_wait: Duration,
}

/// Spawns the owner task; the returned sender is its inbox.
pub fn spawn<T: Tokens>(config: OwnerConfig<T>) -> mpsc::Sender<OwnerMsg> {
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(Owner::new(config, rx).run());
    tx
}

struct Owner<T: Tokens> {
    state: StateDir,
    id: WorktreeId,
    root: PathBuf,
    common_dir: PathBuf,
    git_dir: PathBuf,
    repo: RepoId,
    cache: Option<VectorCache>,
    writer: Option<WriterHandle>,
    model_id: String,
    model: watch::Receiver<EmbeddingState<T>>,
    registry: RegistryHandle,
    started: Instant,
    stopping: watch::Receiver<bool>,
    rx: mpsc::Receiver<OwnerMsg>,
    index: Option<Index>,
    /// `(dev, ino)` of `index.db` as opened; a recreated file means the
    /// handle points at an unlinked inode.
    index_id: Option<(u64, u64)>,
    /// Whether [`Owner::seed_index`] has run: a worktree tries a sibling's
    /// index once, so a failed copy fails one request and the next builds
    /// from scratch.
    seed_tried: bool,
    /// The longest a search waits for a reconcile pass.
    reconcile_wait: Duration,
    /// The pass running off the owner, holding the reconciler; one pass
    /// runs at a time. A search that stops waiting for it leaves it here.
    pass: Option<InFlight<T>>,
    /// A watcher burst arrived while a pass ran off the owner: a barrier
    /// follows once it lands.
    pending_change: bool,
    phase: Phase,
    retriever: Option<Retriever<AneHandle>>,
    report: Option<Report>,
    commit: String,
    watcher: Option<Watcher>,
    /// Whether the feeder holds the books' whole pending set (a `Resync`)
    /// plus every later pass's changes; `false` until the first barrier and
    /// after anything that may have broken that — a failed barrier or a
    /// reopened index.
    sync: bool,
    /// Reconciles `index`, keeping its books between barriers; built at
    /// the first barrier or `Status` and dropped with the index handle it
    /// holds; away with the pass while one runs off the owner. Its books
    /// answer the coverage of `Status` and of
    /// `index --wait`'s frames and every resync's set, and every barrier's
    /// presence is passed on to the retriever, which never reads the
    /// index's hashes itself.
    reconciler: Option<Reconciler>,
    /// The feeder, spawned at the first barrier.
    feeder: Option<mpsc::Sender<feed::FeedMsg>>,
    stage1_tx: mpsc::Sender<Stage1Done>,
    stage1_rx: mpsc::Receiver<Stage1Done>,
    /// The applied phase, published to `index --wait` tasks spawned off
    /// the owner.
    phase_tx: watch::Sender<Phase>,
    /// The embedding server's client; `Status` reads its GPU report.
    server: Arc<ServerClient>,
    /// The spawned `index --wait` tasks the owner has not yet seen finish.
    waits: tokio::task::JoinSet<()>,
    /// Handed to each `index --wait` task; kept so `asks` never closes.
    asker: Asker,
    /// The waits' and the feeder's asks, answered from the reconciler's
    /// books.
    asks: mpsc::Receiver<Ask>,
}

impl<T: Tokens> Owner<T> {
    fn new(config: OwnerConfig<T>, rx: mpsc::Receiver<OwnerMsg>) -> Self {
        let (stage1_tx, stage1_rx) = mpsc::channel(8);
        let (phase_tx, _) = watch::channel(Phase::FirstIndex);
        let (asker, asks) = coverage::channel();
        Self {
            state: config.state,
            id: config.id,
            root: config.root,
            common_dir: config.common_dir,
            git_dir: config.git_dir,
            repo: config.repo,
            cache: None,
            writer: None,
            model_id: config.model_id,
            model: config.model,
            registry: config.registry,
            started: config.started,
            stopping: config.stopping,
            server: config.server,
            rx,
            index: None,
            index_id: None,
            seed_tried: false,
            reconcile_wait: config.reconcile_wait,
            pass: None,
            pending_change: false,
            phase: Phase::FirstIndex,
            retriever: None,
            report: None,
            commit: String::new(),
            watcher: None,
            sync: false,
            reconciler: None,
            feeder: None,
            stage1_tx,
            stage1_rx,
            phase_tx,
            waits: tokio::task::JoinSet::new(),
            asker,
            asks,
        }
    }

    async fn run(mut self) {
        'run: loop {
            if self.pending_change && self.pass.is_none() {
                self.pending_change = false;
                self.changed().await;
            }
            let mut stopping = self.stopping.clone();
            tokio::select! {
                biased;
                done = self.stage1_rx.recv() => {
                    if done.is_none() {
                        break 'run;
                    }
                    self.apply_stage1_done().await;
                }
                // Before the inbox: a frame's ask is cheap, and a stream of
                // requests must not hold a wait's frames back. The books
                // answer only while the reconciler is home; asks made while
                // a pass runs off the owner wait for it to land.
                Some(ask) = self.asks.recv(), if self.pass.is_none() => self.answer(ask).await,
                done = async {
                    match &mut self.pass {
                        Some(pass) => (&mut pass.done).await,
                        None => std::future::pending().await,
                    }
                } => {
                    let pass = self.pass.take().expect("the pass just finished");
                    if let Err(error) = self.finish(&pass.model, joined(done), None).await {
                        tracing::error!(%error, root = %self.root.display(), "reconcile pass failed");
                    }
                }
                msg = self.rx.recv() => {
                    let Some(msg) = msg else { break 'run };
                    let events = msg.events();
                    // The request runs to completion; a client hang-up cancels
                    // only the parts that select on `events.closed()` — never
                    // a barrier, whose busy marker must be cleared by its own
                    // completion message.
                    let quit = tokio::select! {
                        _ = self.handle(msg) => false,
                        _ = stopping.changed() => {
                            send(&events, shutting_down()).await;
                            true
                        }
                    };
                    if quit {
                        break 'run;
                    }
                }
                msg = async {
                    match &mut self.watcher {
                        Some(watcher) => watcher.changed.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    match msg {
                        Some(WatchMsg::Changed) => self.changed().await,
                        Some(WatchMsg::Gone) => {
                            // The worktree root is gone: answer the queued
                            // requests, tell the registry to forget the owner
                            // and exit — the next request spawns a fresh one.
                            self.rx.close();
                            while let Ok(msg) = self.rx.try_recv() {
                                send(&msg.events(), shutting_down()).await;
                            }
                            self.registry.forget(self.root.clone(), self.id).await;
                            break 'run;
                        }
                        // The debounce task died with the watcher; it cannot
                        // happen while the `FsEventWatcher` lives.
                        None => {
                            tracing::error!(
                                root = %self.root.display(),
                                "the watcher ended; edits stop being embedded in the background"
                            );
                            self.watcher = None;
                        }
                    }
                }
                _ = self.stopping.changed() => break 'run,
            }
        }
        // A pass still running off the owner is waited for and left unfed:
        // its index changes are committed, its barrier closes, and the
        // next owner of the worktree resyncs. The reconciler comes home
        // for the waits' asks below.
        if let Some(pass) = self.pass.take() {
            let done = joined(pass.done.await);
            self.reconciler = Some(done.reconciler);
            pass.model.scheduler.barrier(self.repo, false).await;
        }
        // The owner does not leave while a spawned `index --wait` is still
        // answering. A wait parked on the phase watch completes only once
        // its `Stage1Done` is applied, a wait's frames and `Indexed` are
        // counted off the books, and its ack may wait on a feeder whose
        // promoted resync asks the books, so the drain keeps serving both.
        let mut stage1_open = true;
        while !self.waits.is_empty() {
            tokio::select! {
                done = self.stage1_rx.recv(), if stage1_open => {
                    match done {
                        Some(_) => self.apply_stage1_done().await,
                        None => stage1_open = false,
                    }
                }
                Some(ask) = self.asks.recv() => self.answer(ask).await,
                joined = self.waits.join_next() => {
                    if joined.is_none() {
                        break;
                    }
                }
            }
        }
    }

    /// The `Ready` model, or `None` while it is still on its way.
    fn ready(&self) -> Option<Arc<Embedding<T>>> {
        match &*self.model.borrow() {
            EmbeddingState::Ready(model) => Some(model.clone()),
            _ => None,
        }
    }

    /// The repository's shared cache and writer, opened on first need so a
    /// `Status` on a never-indexed repository creates nothing.
    async fn shared(&mut self) -> Result<(VectorCache, WriterHandle), String> {
        if self.cache.is_none() {
            let shared = self
                .registry
                .shared(self.common_dir.clone())
                .await
                .ok_or_else(|| "the daemon is shutting down".to_owned())?
                .map_err(|e| e.to_string())?;
            self.cache = Some(shared.cache);
            self.writer = Some(shared.writer);
        }
        Ok((
            self.cache.clone().expect("opened above"),
            self.writer.clone().expect("opened above"),
        ))
    }

    /// The worktree's index file under the daemon's state dir.
    fn index_path(&self) -> PathBuf {
        self.state.worktree_index(&self.root)
    }

    /// Opens the index on first use, reading the stored phase and the file's
    /// identity; a `Status` on a worktree with no index file never reaches
    /// here. When the worktree has no index file, [`Owner::seed_index`] first
    /// tries another checkout's index.
    async fn ensure_index(&mut self) -> Result<(), String> {
        if self.index.is_none() {
            if !tokio::fs::try_exists(self.index_path())
                .await
                .map_err(|e| e.to_string())?
            {
                self.seed_index().await?;
            }
            let index = Index::open(&self.state, &self.root)
                .await
                .map_err(|e| e.to_string())?;
            let meta = tokio::fs::metadata(self.index_path())
                .await
                .map_err(|e| e.to_string())?;
            let phase = index.phase().await.map_err(|e| e.to_string())?;
            self.index_id = Some(file_id(&meta));
            self.index = Some(index);
            self.set_phase(phase);
        }
        Ok(())
    }

    /// When `index.db` does not exist, copies another checkout's index
    /// that this build's schema, chunker and model recorded — `Maintained`
    /// preferred — into the worktree's state dir, copy-on-write, the copy
    /// stamped `FirstIndex` whatever the source's phase was: the files the
    /// worktree differs in embed as stage-1 work and the phase flips to
    /// `Maintained` once they are done. The sources are the sibling
    /// worktrees `git worktree list` names, then the checkouts the
    /// worktree's remotes name by local path — what a `git clone` of a
    /// local checkout records as its origin. A source in another
    /// repository also gives this repository its vector cache, when it has
    /// none yet. Index rows are worktree-relative and `meta` holds no path,
    /// so a source's index is valid as it is: the first pass restamps
    /// every file whose bytes are unchanged and re-chunks the rest. No
    /// matching source means a fresh index, as before. Runs once per
    /// owner: a failed copy fails this request, leaves no `index.db`, and
    /// the next request builds from scratch.
    async fn seed_index(&mut self) -> Result<(), String> {
        if self.seed_tried {
            return Ok(());
        }
        self.seed_tried = true;
        let (listed, remotes) =
            tokio::join!(sibling_worktrees(&self.root), local_remotes(&self.root));
        let seed = Seed {
            state: self.state.clone(),
            root: self.root.clone(),
            dest: self.index_path(),
            cache: self.state.repo_cache(&self.common_dir),
            model_id: self.model_id.clone(),
        };
        let seeded = async {
            let (listed, remotes) = (listed?, remotes?);
            tokio::task::spawn_blocking(move || seed.copy(&listed, &remotes))
                .await
                .map_err(|e| e.to_string())?
        }
        .await;
        if let Err(error) = &seeded {
            tracing::error!(%error, root = %self.root.display(), "seeding the index from another checkout failed");
        }
        seeded.map(|_| ())
    }

    /// Before every barrier: the index file must still be the inode it was
    /// opened with — a recreated index file under the state dir leaves the
    /// handle writing into an unlinked file. On a mismatch the index, its
    /// reconciler and the retriever are dropped and reopened.
    async fn verify_index(&mut self) -> Result<(), String> {
        let Some(id) = self.index_id else {
            return Ok(());
        };
        let meta = tokio::fs::metadata(self.index_path()).await;
        if matches!(&meta, Ok(meta) if file_id(meta) == id) {
            return Ok(());
        }
        self.index = None;
        self.retriever = None;
        self.index_id = None;
        self.sync = false;
        self.reconciler = None;
        self.set_phase(Phase::FirstIndex);
        self.ensure_index().await
    }

    /// The watcher starts on the first `Search` or `Index`, never on a
    /// `Status`. A watcher that fails to start fails the request: without
    /// it edits are never embedded in the background.
    fn ensure_watcher(&mut self) -> Result<(), String> {
        if self.watcher.is_none() {
            self.watcher =
                Some(super::watch::start(&self.root, &self.git_dir).map_err(|e| e.to_string())?);
        }
        Ok(())
    }

    async fn handle(&mut self, msg: OwnerMsg) {
        match msg {
            OwnerMsg::Search { request, events } => self.search(request, &events).await,
            OwnerMsg::Index { wait, events } => self.index_request(wait, &events).await,
            OwnerMsg::Status { events } => self.status(&events).await,
        }
    }

    async fn search(&mut self, request: SearchRequest, events: &mpsc::Sender<Event>) {
        let total_start = Instant::now();
        let Some(model) = self.ready() else {
            send(
                events,
                error(ErrorKind::Model, "the model is not ready".into()),
            )
            .await;
            return;
        };
        if let Err(message) = self.ensure_index().await {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        if let Err(message) = self.ensure_watcher() {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        if self.shared().await.is_err() {
            send(
                events,
                error(
                    ErrorKind::ShuttingDown,
                    "the daemon is shutting down".into(),
                ),
            )
            .await;
            return;
        }
        let core_request = search::Request {
            query: request.query,
            mode: request.mode.to_core(),
            filters: search::Filters {
                paths: request.paths,
                langs: request.langs,
                kinds: request.kinds,
                symbol: request.symbol,
            },
            budget: request.budget as usize,
            files_only: request.files_only,
        };
        let sched = model.scheduler.clone();
        // The search's window: it opens before the freshness barrier's
        // writer flush and an index's priming reads, so a vector the
        // retrieval's cache reads miss is remembered until the retrieval's
        // `Documents` job lands, and it closes after that job is answered
        // (see `DocumentsJob`).
        sched.barrier(self.repo, true).await;
        let retrieved = self
            .barrier_and_retrieve(&model, &core_request, events)
            .await;
        sched.barrier(self.repo, false).await;
        let Some(Retrieved { barrier_us, result }) = retrieved else {
            return;
        };
        // The stats are taken on every path so a failed search cannot leak
        // its wait or overtaken into the next one.
        let stats = match self.take_stats(&model).await {
            Ok(stats) => stats,
            Err(()) => {
                send(
                    events,
                    error(ErrorKind::ShuttingDown, "scheduler gone".into()),
                )
                .await;
                return;
            }
        };
        let Some(result) = result else {
            return;
        };
        let results = match result {
            Ok(results) => results,
            Err(e) => {
                send(events, search_failure(&e)).await;
                return;
            }
        };
        let total_us = total_start.elapsed().as_micros() as u64;
        tracing::info!(root = %self.root.display(), barrier_us, total_us, "search answered");
        let answer = Answer {
            output: match request.format {
                Format::Text => results.to_text(),
                Format::Json => results.to_json(),
            },
            has_results: !results.is_empty(),
            stats: QueryStats {
                barrier_us,
                indexing_wait_us: stats.wait.as_micros() as u64,
                indexing_overtaken: stats.overtaken,
                embedded_on_the_spot: results.embedded_on_the_spot,
                total_us,
            },
        };
        let _ = send(events, Event::Final(Final::Answer(answer))).await;
    }

    /// The freshness barrier, then the retrieval, inside the search's
    /// window the caller holds open. The search waits for the pass it
    /// triggers, or for one already running, for at most
    /// `reconcile_wait`, one deadline for the whole barrier. A pass that
    /// lands in time gives an answer from the reconciled index. Past the
    /// deadline the pass is left running off the owner and the search
    /// answers from the index as it stands, reporting the pass running;
    /// the retriever leaves out every file that changed since it was
    /// indexed. An index that holds no chunk — a fresh worktree's before
    /// its first pass lands — has no answer to give, so the search waits
    /// for the pass without a deadline. `None` when an error event was
    /// already sent.
    async fn barrier_and_retrieve(
        &mut self,
        model: &Arc<Embedding<T>>,
        request: &search::Request,
        events: &mpsc::Sender<Event>,
    ) -> Option<Retrieved> {
        let start = tokio::time::Instant::now();
        if !send(events, Event::Progress(Progress::Reconciling)).await {
            return None;
        }
        let barrier_start = Instant::now();
        // A retriever is built over the books before the first pass, so
        // that a search which stops waiting has an index to answer from.
        // A pass is running only when a retriever exists.
        if self.pass.is_none()
            && let Err(message) = self.verify_index().await
        {
            send(events, error(ErrorKind::Internal, message)).await;
            return None;
        }
        let primed = self.retriever.is_none();
        if primed && let Err(message) = self.prime(model).await {
            send(events, error(ErrorKind::Internal, message)).await;
            return None;
        }
        let answerable = self
            .report
            .as_ref()
            .expect("a built retriever had a report")
            .chunks_total
            > 0;
        let deadline = answerable.then(|| start + self.reconcile_wait);
        let landed = match self.reach(model, primed, deadline).await {
            Ok(landed) => landed,
            Err(message) => {
                send(events, error(ErrorKind::Search, message)).await;
                return None;
            }
        };
        let barrier_us = barrier_start.elapsed().as_micros() as u64;
        let reconciliation = match landed {
            Some((report, commit)) => Reconciliation::new(commit, &report),
            None => {
                let report = self
                    .report
                    .as_ref()
                    .expect("a built retriever had a report");
                Reconciliation::new(self.commit.clone(), report).while_reconciling()
            }
        };
        self.retrieve(model, request, reconciliation, barrier_us, events)
            .await
    }

    /// Brings a pass to land before `deadline`, or to land at all without
    /// one: a pass this search began (`began`) is the one waited for;
    /// otherwise a pass already running lands first and a pass of the
    /// search's own follows. `None` at the deadline, the pass still
    /// running.
    async fn reach(
        &mut self,
        model: &Arc<Embedding<T>>,
        began: bool,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Option<(Report, String)>, String> {
        if !began {
            if self.pass.is_some() {
                match self.land_by(deadline).await {
                    Ok(Some(_)) => {}
                    Ok(None) => return Ok(None),
                    Err(error) => {
                        tracing::error!(%error, root = %self.root.display(), "reconcile pass failed");
                    }
                }
            }
            self.begin_pass(model).await?;
        }
        self.land_by(deadline).await
    }

    /// [`Owner::land`] with an optional deadline: `None` when the pass is
    /// still running at `deadline`, which does not cancel it.
    async fn land_by(
        &mut self,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Option<(Report, String)>, String> {
        let Some(deadline) = deadline else {
            return self.land(None).await.map(Some);
        };
        let pass = self.pass.as_mut().expect("a pass is running");
        let Ok(done) = tokio::time::timeout_at(deadline, &mut pass.done).await else {
            return Ok(None);
        };
        let pass = self.pass.take().expect("the pass just finished");
        self.finish(&pass.model, joined(done), None).await.map(Some)
    }

    /// Builds the retriever over the open index from `pairs`, the books'
    /// pairs every later pass's presence follows.
    fn build_retriever(
        &mut self,
        model: &Arc<Embedding<T>>,
        pairs: Vec<(ContentHash, Side)>,
    ) -> Result<(), String> {
        let knn_threads = std::thread::available_parallelism().map_err(|e| e.to_string())?;
        let handle = AneHandle {
            worktree: self.id,
            repo: self.repo,
            model_id: model.id.clone(),
            sched: model.scheduler.tx(),
            writer: self.writer.clone().expect("opened by shared"),
        };
        let retriever = Retriever::new(
            self.index.as_ref().expect("opened").clone(),
            self.cache.clone().expect("opened by shared"),
            handle,
            self.root.clone(),
            knn_threads,
            pairs,
        )
        .map_err(|e| e.to_string())?;
        self.retriever = Some(retriever);
        Ok(())
    }

    /// Before the first pass over an open index, seeded or fresh: its
    /// books are read whole, and the retriever and the searches' freshness
    /// input are taken from them; then the first pass starts off the
    /// owner. That pass reads every file whose stat moved — every file of
    /// a fresh checkout — so a search that stops waiting for it answers
    /// from the copy; the retriever follows the pass's whole presence once
    /// it lands. Runs inside the search's window, which covers the books'
    /// cache reads.
    async fn prime(&mut self, model: &Arc<Embedding<T>>) -> Result<(), String> {
        let index = self.index.clone().expect("opened");
        let root = self.root.clone();
        let git_dir = self.git_dir.clone();
        let common_dir = self.common_dir.clone();
        let reconciler = self.reconciler();
        let (counts, head, unchunkables) = tokio::join!(
            reconciler.counts(),
            git_head(&root, &git_dir, &common_dir),
            index.unchunkables()
        );
        counts.map_err(|e| e.to_string())?;
        let unchunkables = unchunkables.map_err(|e| e.to_string())?;
        let books = reconciler.books().expect("counting loaded the books");
        let report = Report {
            chunks_total: books.chunks_total(),
            chunks_with_vector: books.chunks_with_vector(),
            doc_chunks: books.doc_chunks(),
            skipped: unchunkables
                .into_iter()
                .map(|record| Skipped {
                    path: record.state.path,
                    reason: record.reason.into(),
                })
                .collect(),
            ..Report::default()
        };
        let pairs = books.pairs();
        self.build_retriever(model, pairs)?;
        self.report = Some(report);
        self.commit = head?;
        self.begin_pass(model).await
    }

    /// The retrieval, after the barrier or while a pass runs, inside the
    /// search's window the caller holds open. `None` when an error event
    /// was already sent.
    async fn retrieve(
        &mut self,
        model: &Arc<Embedding<T>>,
        request: &search::Request,
        reconciliation: Reconciliation,
        barrier_us: u64,
        events: &mpsc::Sender<Event>,
    ) -> Option<Retrieved> {
        // Reset the accumulated query stats so a search reports only its own.
        if let Err(()) = self.reset_stats(model).await {
            send(
                events,
                error(ErrorKind::ShuttingDown, "scheduler gone".into()),
            )
            .await;
            return None;
        }
        let counter = BudgetCounter::<T>(model.counter.clone());
        // Only the retrieval cancels on a hang-up: a barrier always runs to
        // completion.
        let result = tokio::select! {
            result = self
                .retriever
                .as_mut()
                .expect("built before the retrieval")
                .search(request, reconciliation, &counter) => Some(result),
            _ = events.closed() => None,
        };
        Some(Retrieved { barrier_us, result })
    }

    /// Drops this worktree's accumulated query stats; `Err` when the
    /// scheduler is gone.
    async fn reset_stats(&self, model: &Arc<Embedding<T>>) -> Result<(), ()> {
        model
            .scheduler
            .take_stats(self.id)
            .await
            .map(|_| ())
            .map_err(|_| ())
    }

    /// Takes this worktree's accumulated query stats; `Err` when the
    /// scheduler is gone.
    async fn take_stats(
        &self,
        model: &Arc<Embedding<T>>,
    ) -> Result<super::scheduler::AneStats, ()> {
        model.scheduler.take_stats(self.id).await.map_err(|_| ())
    }

    async fn index_request(&mut self, wait: bool, events: &mpsc::Sender<Event>) {
        let Some(model) = self.ready() else {
            send(
                events,
                error(ErrorKind::Model, "the model is not ready".into()),
            )
            .await;
            return;
        };
        if let Err(message) = self.ensure_index().await {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        if let Err(message) = self.ensure_watcher() {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        if self.shared().await.is_err() {
            send(
                events,
                error(
                    ErrorKind::ShuttingDown,
                    "the daemon is shutting down".into(),
                ),
            )
            .await;
            return;
        }
        if !send(events, Event::Progress(Progress::Reconciling)).await {
            return;
        }
        let (ack_tx, ack_rx) = oneshot::channel::<Result<(), String>>();
        let (report, _) = match self.barrier(&model, Some(ack_tx)).await {
            Ok(done) => done,
            Err(message) => {
                send(events, error(ErrorKind::Internal, message)).await;
                return;
            }
        };
        if !wait {
            let _ = send(
                events,
                Event::Final(Final::Indexed {
                    with_vector: report.chunks_with_vector,
                    total: report.chunks_total,
                }),
            )
            .await;
            return;
        }
        // The wait must not occupy the owner — a `Search` or `Status` for
        // this worktree answers while indexing runs. It moves into a
        // spawned task the owner joins before leaving.
        self.waits.spawn(index_wait(IndexWait {
            events: events.clone(),
            sched: model.scheduler.clone(),
            worktree: self.id,
            ack: ack_rx,
            coverage: self.asker.clone(),
            writer: self.writer.as_ref().expect("opened").clone(),
            phase: self.phase_tx.subscribe(),
            stopping: self.stopping.clone(),
        }));
    }

    async fn status(&mut self, events: &mpsc::Sender<Event>) {
        // The coverage is counted off the books, which a running pass holds.
        self.settle().await;
        let db = self.index_path();
        let index_exists = match tokio::fs::try_exists(&db).await {
            Ok(exists) => exists,
            Err(e) => {
                send(events, error(ErrorKind::Internal, e.to_string())).await;
                return;
            }
        };
        // A `Status` never creates an index: only an existing file is opened,
        // and an opened handle is checked against the file on disk.
        if index_exists && let Err(message) = self.verify_index().await {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        if index_exists && let Err(message) = self.ensure_index().await {
            send(events, error(ErrorKind::Internal, message)).await;
            return;
        }
        let sched = self.ready().map(|m| m.scheduler.clone());
        let id = self.id;
        let counts = async {
            match &sched {
                Some(sched) => sched.counts_for(id).await,
                None => Ok(Default::default()),
            }
        };
        let gpu = async {
            // The GPU instance lives in the server now; `GET /status`
            // reports it. A server that cannot be reached reports like a
            // not-ready one, as before.
            self.server
                .status()
                .await
                .map(|body| body.gpu.to_wire())
                .unwrap_or(repo_search_client::protocol::GpuStatus::Absent { blocked: None })
        };
        let index = if index_exists {
            self.index.clone()
        } else {
            None
        };
        let phase = async {
            match &index {
                Some(index) => Some(index.phase().await),
                None => None,
            }
        };
        // Independent reads run together; the coverage counts wait on the
        // stage-1 completion below.
        let (phase, counts, gpu, worktrees) =
            tokio::join!(phase, counts, gpu, self.registry.count());
        let (Ok(counts), gpu, Some(worktrees)) = (counts, gpu, worktrees) else {
            send(events, shutting_down()).await;
            return;
        };
        let index_status = match phase {
            None => None,
            Some(phase) => {
                let phase = match phase {
                    Ok(phase) => phase,
                    Err(e) => {
                        send(events, error(ErrorKind::Internal, e.to_string())).await;
                        return;
                    }
                };
                // The scheduler already completed stage 1 but its
                // `Stage1Done` has not been applied: wait for it so `Status`
                // never reports a phase older than the scheduler's own.
                let mut phase = phase;
                if counts.stage1_done && phase == Phase::FirstIndex {
                    if self.stage1_rx.recv().await.is_none() {
                        send(events, shutting_down()).await;
                        return;
                    }
                    self.apply_stage1_done().await;
                    phase = self.phase;
                }
                if let Err(message) = self.shared().await {
                    send(events, error(ErrorKind::Internal, message)).await;
                    return;
                }
                // From the books the barriers keep: no chunk row is read and
                // no hash looked up, only the vectors stored since.
                let coverage = match self.reconciler().counts().await {
                    Ok(coverage) => coverage,
                    Err(e) => {
                        send(events, error(ErrorKind::Internal, e.to_string())).await;
                        return;
                    }
                };
                tracing::debug!(root = %self.root.display(),
                                chunk_rows = coverage.reads.chunk_rows,
                                cache_probes = coverage.reads.cache_probes,
                                cache_slots = coverage.reads.cache_slots, "status counted");
                Some(IndexStatus {
                    phase: phase.to_wire(),
                    chunks_total: coverage.chunks_total,
                    chunks_with_vector: coverage.chunks_with_vector,
                    queued_stage1: counts.queued_stage1,
                    queued_background: counts.queued_background,
                    in_flight: counts.in_flight,
                })
            }
        };
        let model = match &*self.model.borrow() {
            EmbeddingState::Absent => ModelStatus::Downloading {
                received: 0,
                total: None,
            },
            EmbeddingState::Downloading { received, total } => ModelStatus::Downloading {
                received: *received,
                total: *total,
            },
            EmbeddingState::Loading => ModelStatus::Loading,
            EmbeddingState::Ready(model) => ModelStatus::Ready {
                model_id: model.id.clone(),
            },
            EmbeddingState::Failed(message) | EmbeddingState::Fatal(message) => {
                ModelStatus::Failed {
                    message: message.clone(),
                }
            }
        };
        let report = StatusReport {
            worktree: self.root.clone(),
            index: index_status,
            model,
            daemon: repo_search_client::protocol::DaemonStatus {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                pid: std::process::id(),
                uptime_s: self.started.elapsed().as_secs(),
                worktrees,
                gpu,
            },
        };
        let _ = send(events, Event::Final(Final::Status(report))).await;
    }

    /// The freshness barrier: a pass still running off the owner lands
    /// first, then a pass of its own runs and lands (see
    /// [`Owner::begin_pass`] and [`Owner::finish`]). It never cancels.
    async fn barrier(
        &mut self,
        model: &Arc<Embedding<T>>,
        ack: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<(Report, String), String> {
        self.settle().await;
        self.begin_pass(model).await?;
        self.land(ack).await
    }

    /// Lands the pass running off the owner, if any; its failure is
    /// logged, as a watcher barrier's is.
    async fn settle(&mut self) {
        if self.pass.is_some()
            && let Err(error) = self.land(None).await
        {
            tracing::error!(%error, root = %self.root.display(), "reconcile pass failed");
        }
    }

    /// Starts a pass on a task of its own, which takes the reconciler: the
    /// writer flush, then `reconcile` and `HEAD` resolution
    /// concurrently. `Barrier { running: true }` goes out before the
    /// writer flush, so a vector the flush leaves uncommitted is reported
    /// to the scheduler after the barrier began, and the scheduler drops
    /// it from this barrier's `Enqueue` if the read missed it. The pass's
    /// busy marker is cleared by the feeder once it lands, or on failure.
    async fn begin_pass(&mut self, model: &Arc<Embedding<T>>) -> Result<(), String> {
        assert!(self.pass.is_none(), "one reconcile pass runs at a time");
        self.verify_index().await?;
        model.scheduler.barrier(self.repo, true).await;
        self.reconciler();
        let reconciler = self.reconciler.take().expect("built above");
        let done = tokio::spawn(run_pass(
            reconciler,
            self.writer.clone().expect("opened"),
            model.counter.clone(),
            self.root.clone(),
            self.git_dir.clone(),
            self.common_dir.clone(),
        ));
        self.pass = Some(InFlight {
            done,
            model: model.clone(),
        });
        Ok(())
    }

    /// Waits for the running pass and takes its outcome (see
    /// [`Owner::finish`]).
    async fn land(
        &mut self,
        ack: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<(Report, String), String> {
        let pass = self.pass.take().expect("a pass is running");
        let done = joined(pass.done.await);
        self.finish(&pass.model, done, ack).await
    }

    /// A finished pass: the reconciler comes home, the retriever follows
    /// the pass, and its outcome goes to the feeder, which orders it into
    /// the scheduler.
    async fn finish(
        &mut self,
        model: &Arc<Embedding<T>>,
        done: PassDone,
        ack: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<(Report, String), String> {
        self.reconciler = Some(done.reconciler);
        match self.passed(done.outcome).await {
            Ok((report, commit, feed)) => {
                self.report = Some(report.clone());
                self.commit = commit.clone();
                self.sync = true;
                let resync = matches!(feed, Feed::Resync { .. });
                let class = match self.phase {
                    Phase::FirstIndex => IndexClass::Stage1,
                    Phase::Maintained => IndexClass::Background,
                };
                self.feed(model, FeedMsg { feed, class, ack }).await;
                tracing::info!(root = %self.root.display(), files_changed = report.files_changed(),
                                  resync, chunk_rows = report.reads.chunk_rows,
                                  cache_probes = report.reads.cache_probes,
                                  cache_slots = report.reads.cache_slots, "barrier done");

                Ok((report, commit))
            }
            Err(message) => {
                self.sync = false;
                drop(ack);
                model.scheduler.barrier(self.repo, false).await;
                Err(message)
            }
        }
    }

    /// Hands `msg` to the feeder. A resync the feeder promotes after a
    /// failed feed asks the books before it takes the next feed, so asks
    /// are answered while the feeder's inbox is full: the owner never waits
    /// on a feeder that waits on it.
    async fn feed(&mut self, model: &Arc<Embedding<T>>, msg: FeedMsg) {
        let feeder = self.feeder(model);
        let permit = loop {
            tokio::select! {
                biased;
                permit = feeder.reserve() => {
                    break permit.expect("the feeder runs while the owner holds its sender");
                }
                Some(ask) = self.asks.recv() => self.answer(ask).await,
            }
        };
        permit.send(msg);
    }

    /// The feeder, spawned on first use; the writer is open by then (every
    /// barrier caller ran `shared` first).
    fn feeder(&mut self, model: &Arc<Embedding<T>>) -> mpsc::Sender<feed::FeedMsg> {
        if self.feeder.is_none() {
            self.feeder = Some(feed::spawn(FeederConfig::<T> {
                worktree: self.id,
                repo: self.repo,
                root: self.root.clone(),
                books: self.asker.clone(),
                writer: self.writer.clone().expect("opened"),
                counter: model.counter.clone(),
                sched: model.scheduler.clone(),
                stage1_done: self.stage1_tx.clone(),
            }));
        }
        self.feeder.as_ref().expect("spawned above").clone()
    }

    /// A spawned `index --wait`'s or the feeder's ask, answered from the
    /// books; an owner whose index failed to reopen has none to answer
    /// from. The cache is open: only a barrier or an `Index` request, both
    /// after `shared`, spawn the feeder or a wait.
    async fn answer(&mut self, ask: Ask) {
        let reconciler = self.index.is_some().then(|| self.reconciler());
        ask.answer(reconciler).await;
    }

    /// The reconciler of the open index, built on first use; the index and
    /// cache are open by then.
    fn reconciler(&mut self) -> &mut Reconciler {
        self.reconciler.get_or_insert_with(|| {
            Reconciler::new(
                self.index.clone().expect("opened"),
                self.cache.clone().expect("opened"),
                self.model_id.clone(),
                self.root.clone(),
            )
        })
    }

    /// A landed pass's outcome: the retriever follows it, and the feed it
    /// leaves for the feeder is listed, with the report and `HEAD`.
    async fn passed(
        &mut self,
        outcome: Result<Passed, String>,
    ) -> Result<(Report, String, Feed), String> {
        let Passed { reconciled, head } = outcome?;
        // The pass is committed: the retriever follows it whatever happens
        // next, or its vector indexes would part from the books.
        if let Some(retriever) = &self.retriever {
            retriever
                .follow(reconciled.presence)
                .await
                .map_err(|e| e.to_string())?;
        }
        let commit = head?;
        // A `Change` is enough when the feeder provably holds the books'
        // set: anything else is a resync — the first barrier, a rechunk or
        // a reopened index. Its set is listed from the books the pass just
        // brought up to date, here inside the barrier, so it reads no chunk
        // row and looks up no hash; the feeder rebuilds the texts.
        let feed = match reconciled.changes {
            Some(changes) if self.sync => Feed::Change(changes),
            changes => Feed::Resync {
                missing: self
                    .reconciler()
                    .missing()
                    .await
                    .map_err(|e| e.to_string())?,
                known: changes.map(|changes| changes.added).unwrap_or_default(),
            },
        };
        Ok((reconciled.report, commit, feed))
    }

    /// A watcher burst: the same pass as a query's, answered nowhere and
    /// always without ignored files. While a pass runs off the owner the
    /// burst waits for it to land: that pass may have read the files
    /// before they changed. Once a search has built the retriever the
    /// pass runs off the owner, so no pass holds the inbox past a search's
    /// wait; before that it runs inline, as no search can answer without
    /// the retriever.
    async fn changed(&mut self) {
        if self.pass.is_some() {
            self.pending_change = true;
            return;
        }
        let Some(model) = self.ready() else {
            return;
        };
        if let Err(error) = self.ensure_index().await {
            tracing::error!(%error, root = %self.root.display(), "watcher barrier: index failed");
            return;
        }
        if let Err(error) = self.shared().await {
            tracing::error!(%error, root = %self.root.display(), "watcher barrier: shared state failed");
            return;
        }
        // A reopened index drops the retriever: settled before the choice
        // below, so a pass off the owner always has one to answer from.
        if let Err(error) = self.verify_index().await {
            tracing::error!(%error, root = %self.root.display(), "watcher barrier: index failed");
            return;
        }
        let begun = if self.retriever.is_some() {
            self.begin_pass(&model).await
        } else {
            self.barrier(&model, None).await.map(|_| ())
        };
        if let Err(error) = begun {
            tracing::error!(%error, root = %self.root.display(), "watcher barrier failed");
        }
    }

    /// `Stage1Done`: the scheduler flushed every stage-1 vector. The
    /// transition is idempotent — a `Stage1` change adding a small chunk
    /// after completion can deliver it twice.
    async fn apply_stage1_done(&mut self) {
        if self.phase == Phase::Maintained {
            return;
        }
        let Some(index) = self.index.clone() else {
            return;
        };
        match index.set_phase(Phase::Maintained).await {
            Ok(()) => self.set_phase(Phase::Maintained),
            Err(error) => {
                tracing::error!(%error, "set_phase(maintained) failed; the worktree stays first-index")
            }
        }
    }

    /// Sets the phase and publishes it: `index --wait` tasks read it off
    /// the watch rather than the owner's `stage1_rx`.
    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
        self.phase_tx.send_replace(phase);
    }
}

/// Everything an `index --wait` needs once its barrier ran; owned by the
/// spawned wait task, never by the owner.
struct IndexWait {
    /// The request's events sink.
    events: mpsc::Sender<Event>,
    /// The scheduler, for the counts watch.
    sched: SchedulerHandle,
    /// The worktree the wait covers.
    worktree: WorktreeId,
    /// Resolves once the barrier's `Enqueue` is in the scheduler's inbox,
    /// or with why there is none.
    ack: oneshot::Receiver<Result<(), String>>,
    /// The owner's books, asked for each frame's and `Indexed`'s coverage;
    /// the wait reads neither the index nor the cache itself.
    coverage: Asker,
    /// The repository's writer, flushed before `Indexed` claims coverage.
    writer: WriterHandle,
    /// The owner's phase watch; `Maintained` releases a first-index wait.
    phase: watch::Receiver<Phase>,
    /// The daemon's shutdown flag.
    stopping: watch::Receiver<bool>,
}

/// The tail of an `index --wait`, run off the owner: coverage frames while
/// the scheduler drains the enqueue, the stage-1 completion off the phase
/// watch, then the counted `Indexed`. Cancels on a client hang-up and
/// answers `ShuttingDown` once the daemon begins stopping.
async fn index_wait(wait: IndexWait) {
    let IndexWait {
        events,
        sched,
        worktree,
        ack,
        coverage,
        writer,
        mut phase,
        mut stopping,
    } = wait;
    // The barrier's `Enqueue` must be in the scheduler's inbox before the
    // `WatchCounts` the ack orders it behind; then the watch's seed
    // already counts the enqueued items.
    match ack.await {
        Ok(Ok(())) => {}
        Ok(Err(message)) => {
            send(&events, error(ErrorKind::Internal, message)).await;
            return;
        }
        Err(_) => {
            send(
                &events,
                error(ErrorKind::ShuttingDown, "scheduler gone".into()),
            )
            .await;
            return;
        }
    }
    let mut counts = match sched.watch_counts(worktree).await {
        Ok(counts) => counts,
        Err(_) => {
            send(
                &events,
                error(ErrorKind::ShuttingDown, "scheduler gone".into()),
            )
            .await;
            return;
        }
    };
    let mut sent: Option<(u64, u64)> = None;
    let mut last_send_at: Option<Instant> = None;
    let mut dirty = true;
    loop {
        let remaining = {
            let counts = counts.borrow_and_update();
            counts.queued_stage1 + counts.queued_background + counts.in_flight
        };
        if remaining == 0 {
            break;
        }
        let throttled = last_send_at.is_some_and(|at| at.elapsed() < COVERAGE_INTERVAL);
        if dirty && !throttled {
            let Some(counts) = ask(&coverage, &events).await else {
                return;
            };
            let frame = (counts.chunks_with_vector, counts.chunks_total);
            if sent != Some(frame) {
                let (with_vector, total) = frame;
                if !send(
                    &events,
                    Event::Progress(Progress::Coverage { with_vector, total }),
                )
                .await
                {
                    return;
                }
                sent = Some(frame);
                last_send_at = Some(Instant::now());
            }
            dirty = false;
            continue;
        }
        // Wait for a counts change or, while a report is pending, the
        // throttle deadline.
        let deadline = last_send_at
            .map(|at| at + COVERAGE_INTERVAL)
            .unwrap_or_else(Instant::now);
        tokio::select! {
            changed = counts.changed() => {
                if changed.is_err() {
                    return;
                }
                dirty = true;
            }
            _ = tokio::time::sleep_until(deadline.into()), if dirty => {}
            _ = events.closed() => return,
            _ = stopped(&mut stopping) => {
                send(&events, shutting_down()).await;
                return;
            }
        }
    }
    // Every pending chunk is embedded; commit the last ones before
    // answering so `Indexed` is a durable claim.
    if writer.flush().await.is_err() {
        send(
            &events,
            error(ErrorKind::Internal, "vector writer failed".into()),
        )
        .await;
        return;
    }
    if *phase.borrow() == Phase::FirstIndex {
        // Stage-1 completion is already in flight: the owner applies the
        // `Stage1Done` and publishes `Maintained` on this watch.
        tokio::select! {
            owner_gone = async {
                phase.wait_for(|phase| *phase == Phase::Maintained).await.is_err()
            } => {
                if owner_gone {
                    // The owner is gone; the wait cannot outlive it.
                    send(&events, shutting_down()).await;
                    return;
                }
            }
            _ = events.closed() => return,
            _ = stopped(&mut stopping) => {
                send(&events, shutting_down()).await;
                return;
            }
        }
    }
    // `Indexed` is counted, not asserted: the books after the flush above,
    // which see every vector it committed.
    let Some(counts) = ask(&coverage, &events).await else {
        return;
    };
    let _ = send(
        &events,
        Event::Final(Final::Indexed {
            with_vector: counts.chunks_with_vector,
            total: counts.chunks_total,
        }),
    )
    .await;
}

/// The owner's coverage count now; `None` once the reply's final event is
/// sent or the client hung up. The owner answers between its requests, and
/// in its shutdown drain until every wait is done, so only a hang-up cuts
/// an ask short.
async fn ask(coverage: &Asker, events: &mpsc::Sender<Event>) -> Option<Counts> {
    tokio::select! {
        counts = coverage.now() => match counts {
            Ok(counts) => Some(counts),
            Err(AskError::OwnerGone) => {
                send(events, shutting_down()).await;
                None
            }
            Err(AskError::Books(message)) => {
                send(events, error(ErrorKind::Internal, message)).await;
                None
            }
        },
        _ = events.closed() => None,
    }
}

/// Completes once `stopping` shows `true` or its sender is gone.
async fn stopped(stopping: &mut watch::Receiver<bool>) {
    let _ = stopping.wait_for(|stopping| *stopping).await;
}

/// A reconcile pass running off the owner: one a search stopped waiting
/// for at its deadline, or the first pass over an index, while searches
/// answer from the index as it stands.
struct InFlight<T: Tokens> {
    /// Hands the reconciler back with the pass's outcome.
    done: tokio::task::JoinHandle<PassDone>,
    /// The model the pass runs under; its scheduler takes the pass's feed.
    model: Arc<Embedding<T>>,
}

/// A finished pass: the reconciler it took, and what it did.
struct PassDone {
    reconciler: Reconciler,
    /// The committed pass, or why the writer flush or the pass failed.
    outcome: Result<Passed, String>,
}

/// A committed pass and `HEAD`, read alongside it.
struct Passed {
    reconciled: Reconciled,
    /// Resolved `HEAD` commit hash, or why it failed.
    head: Result<String, String>,
}

/// A pass: the writer flush, then `reconcile` and `HEAD` resolution
/// concurrently. The reconciler comes back whatever happened.
async fn run_pass(
    mut reconciler: Reconciler,
    writer: WriterHandle,
    counter: Arc<dyn TokenCounter>,
    root: PathBuf,
    git_dir: PathBuf,
    common_dir: PathBuf,
) -> PassDone {
    if let Err(e) = writer.flush().await {
        return PassDone {
            reconciler,
            outcome: Err(format!("vector writer flush: {e}")),
        };
    }
    let (reconciled, head) = tokio::join!(
        reconciler.reconcile(CHUNKER_FINGERPRINT, counter),
        git_head(&root, &git_dir, &common_dir),
    );
    let outcome = reconciled
        .map(|reconciled| Passed { reconciled, head })
        .map_err(|e| e.to_string());
    PassDone {
        reconciler,
        outcome,
    }
}

/// A pass task's result; a panic on it panics here. The owner never
/// aborts a pass.
fn joined(done: Result<PassDone, tokio::task::JoinError>) -> PassDone {
    match done {
        Ok(done) => done,
        Err(error) => std::panic::resume_unwind(error.into_panic()),
    }
}

/// Outcome of resolving `HEAD` directly from git's on-disk ref files.
#[derive(Debug, PartialEq, Eq)]
enum HeadFile {
    /// Resolved to a 40- or 64-hex commit OID.
    Commit(String),
    /// Symbolic ref points to an unborn branch (no loose or packed ref).
    Unborn,
    /// Unrecognized or non-files ref backend (e.g. reftable): defer to `git`.
    Fallback,
}

/// Maximum number of symbolic ref hops followed before deferring to `git`.
const MAX_SYMREF_DEPTH: usize = 10;

/// Whether `bytes` is a valid SHA-1 (40 hex) or SHA-256 (64 hex) object id.
fn is_oid(bytes: &[u8]) -> bool {
    (bytes.len() == 40 || bytes.len() == 64) && bytes.iter().all(u8::is_ascii_hexdigit)
}

/// Matches git's `is_per_worktree_ref`: pseudorefs without `/` and the
/// per-worktree ref namespaces live in `git_dir`, while shared refs live in
/// `common_dir`.
fn is_per_worktree_ref(ref_name: &str) -> bool {
    !ref_name.contains('/')
        || ref_name.starts_with("refs/bisect/")
        || ref_name.starts_with("refs/worktree/")
        || ref_name.starts_with("refs/rewritten/")
}

/// Resolves `HEAD` directly from `<git_dir>/HEAD`, loose refs and
/// `<common_dir>/packed-refs` without spawning `git`.
fn read_head_file(git_dir: &Path, common_dir: &Path) -> HeadFile {
    let mut current_ref = String::from("HEAD");
    for _ in 0..MAX_SYMREF_DEPTH {
        if current_ref == "refs/heads/.invalid" {
            // Reftable stub `HEAD` file.
            return HeadFile::Fallback;
        }
        if current_ref.is_empty()
            || current_ref.starts_with('/')
            || current_ref.contains('\0')
            || current_ref
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return HeadFile::Fallback;
        }

        let (loose_path, lookup_packed) =
            if let Some(rest) = current_ref.strip_prefix("main-worktree/") {
                (common_dir.join(rest), false)
            } else if is_per_worktree_ref(&current_ref) {
                (git_dir.join(&current_ref), false)
            } else {
                (common_dir.join(&current_ref), true)
            };

        match fs::read(&loose_path) {
            Ok(bytes) => {
                let trimmed = bytes.trim_ascii();
                if let Some(target) = trimmed.strip_prefix(b"ref:") {
                    let Ok(next) = std::str::from_utf8(target.trim_ascii()) else {
                        return HeadFile::Fallback;
                    };
                    current_ref = next.to_owned();
                    continue;
                }
                if is_oid(trimmed) {
                    let oid = std::str::from_utf8(trimmed)
                        .expect("hex digits are ASCII")
                        .to_ascii_lowercase();
                    return HeadFile::Commit(oid);
                }
                return HeadFile::Fallback;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if current_ref == "HEAD" {
                    // A dangling symlink `HEAD` names an unborn branch unless
                    // the repository uses reftable.
                    if fs::read_link(&loose_path).is_ok() {
                        if common_dir.join("reftable").is_dir() {
                            return HeadFile::Fallback;
                        }
                        return HeadFile::Unborn;
                    }
                    return HeadFile::Fallback;
                }
                if common_dir.join("reftable").is_dir() {
                    return HeadFile::Fallback;
                }
                if lookup_packed {
                    match lookup_packed_ref(common_dir, current_ref.as_bytes()) {
                        PackedRef::Found(oid) => return HeadFile::Commit(oid),
                        PackedRef::Missing => {}
                        PackedRef::Error => return HeadFile::Fallback,
                    }
                }
                if has_reftable_config(common_dir) {
                    return HeadFile::Fallback;
                }
                return HeadFile::Unborn;
            }
            Err(_) => return HeadFile::Fallback,
        }
    }
    HeadFile::Fallback
}

enum PackedRef {
    Found(String),
    Missing,
    Error,
}

fn lookup_packed_ref(common_dir: &Path, ref_name: &[u8]) -> PackedRef {
    let bytes = match fs::read(common_dir.join("packed-refs")) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return PackedRef::Missing,
        Err(_) => return PackedRef::Error,
    };
    for raw in bytes.split(|&b| b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() || line[0] == b'#' || line[0] == b'^' {
            continue;
        }
        if let Some(space) = line.iter().position(|&b| b == b' ') {
            let oid = &line[..space];
            let name = &line[space + 1..];
            if name == ref_name && is_oid(oid) {
                let oid = std::str::from_utf8(oid)
                    .expect("hex digits are ASCII")
                    .to_ascii_lowercase();
                return PackedRef::Found(oid);
            }
        }
    }
    PackedRef::Missing
}

/// Checks whether `<common_dir>/config` declares `refStorage = reftable`
/// (only called when a ref is missing from loose and packed refs).
fn has_reftable_config(common_dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(common_dir.join("config")) else {
        return false;
    };
    text.lines().any(|line| {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        let Some((key, value)) = line.split_once('=') else {
            return false;
        };
        key.trim().eq_ignore_ascii_case("refstorage")
            && value.trim().eq_ignore_ascii_case("reftable")
    })
}

/// The commit `HEAD` of the worktree at `root` names. Reads `<git_dir>/HEAD`,
/// loose refs and `<common_dir>/packed-refs` in-process, falling back to
/// `git rev-parse HEAD` only for non-files ref backends (such as reftable)
/// or unexpected states.
async fn git_head(root: &Path, git_dir: &Path, common_dir: &Path) -> Result<String, String> {
    let git_dir = git_dir.to_path_buf();
    let common_dir = common_dir.to_path_buf();
    let resolved = tokio::task::spawn_blocking(move || read_head_file(&git_dir, &common_dir))
        .await
        .map_err(|e| e.to_string())?;
    match resolved {
        HeadFile::Commit(oid) => Ok(oid),
        HeadFile::Unborn => Err(format!(
            "git rev-parse HEAD failed: {} has no commits yet",
            root.display()
        )),
        HeadFile::Fallback => git_head_subprocess(root).await,
    }
}

async fn git_head_subprocess(root: &Path) -> Result<String, String> {
    let head = tokio::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .await
        .map_err(|e| e.to_string())?;
    if !head.status.success() {
        return Err(format!(
            "git rev-parse HEAD failed: {}",
            String::from_utf8_lossy(&head.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&head.stdout).trim().to_owned())
}

/// Every worktree of the repository `git worktree list` names, as listed.
async fn sibling_worktrees(root: &Path) -> Result<Vec<PathBuf>, String> {
    let output = tokio::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["worktree", "list", "--porcelain", "-z"])
        .output()
        .await
        .map_err(|e| format!("git worktree list: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "git worktree list failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(output
        .stdout
        .split(|&byte| byte == 0)
        .filter_map(|field| field.strip_prefix(b"worktree "))
        .map(|path| PathBuf::from(OsStr::from_bytes(path)))
        .collect())
}

/// The checkouts the worktree's remotes name by local path — an absolute
/// path or a `file://` URL — as `git clone` of a local checkout records
/// its origin.
async fn local_remotes(root: &Path) -> Result<Vec<PathBuf>, String> {
    let output = tokio::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["config", "-z", "--get-regexp", r"^remote\..*\.url$"])
        .output()
        .await
        .map_err(|e| format!("git config: {e}"))?;
    // Status 1: no remote has a URL.
    if output.status.code() == Some(1) {
        return Ok(Vec::new());
    }
    if !output.status.success() {
        return Err(format!(
            "git config --get-regexp failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    // `-z`: each entry is the key, a newline, the value, then a NUL.
    Ok(output
        .stdout
        .split(|&byte| byte == 0)
        .filter_map(|entry| {
            let newline = entry.iter().position(|&byte| byte == b'\n')?;
            let url = &entry[newline + 1..];
            let path = url.strip_prefix(b"file://").unwrap_or(url);
            path.starts_with(b"/")
                .then(|| PathBuf::from(OsStr::from_bytes(path)))
        })
        .collect())
}

/// What a seed copy needs, moved onto a blocking thread.
struct Seed {
    state: StateDir,
    /// The canonical root of the worktree being seeded.
    root: PathBuf,
    /// Its `index.db`.
    dest: PathBuf,
    /// Its repository's vector cache directory.
    cache: PathBuf,
    model_id: String,
}

/// A checkout a seed may copy from.
struct Source {
    /// Its index.
    index: PathBuf,
    /// Its canonical root, when it is a remote's checkout rather than a
    /// listed sibling: its repository may have a vector cache of its own.
    remote: Option<PathBuf>,
}

impl Seed {
    /// Canonicalizes each sibling `git worktree list` named, then each
    /// checkout a remote names, to its on-disk spelling, reads the `meta`
    /// of each one's index on a read-only connection — a writer serializes
    /// the read behind its commit under the busy timeout — and takes one
    /// matching this build's chunker and model, `Maintained` preferred and
    /// siblings first. A remote's checkout in another repository first
    /// gives its vector cache to this repository's, when this one has
    /// none ([`store::clone_cache`]); the index is then copied
    /// ([`store::clone_index`]) to a temporary file beside `dest`, stamped
    /// `FirstIndex` and linked to `dest`. A `dest` that appeared while the
    /// copy ran is left to its opener. A candidate whose directory is gone
    /// is no source; every other error fails the seed. Returns whether
    /// `dest` is the copy.
    fn copy(&self, listed: &[PathBuf], remotes: &[PathBuf]) -> Result<bool, String> {
        let mut source: Option<Source> = None;
        let candidates = listed
            .iter()
            .map(|path| (path, false))
            .chain(remotes.iter().map(|path| (path, true)));
        for (candidate, remote) in candidates {
            let path = match spelling::canonical(candidate) {
                Ok(path) => path,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("{}: {e}", candidate.display())),
            };
            if path == self.root {
                continue;
            }
            let index = self.state.worktree_index(&path);
            if !index
                .try_exists()
                .map_err(|e| format!("{}: {e}", index.display()))?
            {
                continue;
            }
            let Some(meta) =
                store::stored_meta(&index).map_err(|e| format!("{}: {e}", index.display()))?
            else {
                continue;
            };
            if meta.chunker == CHUNKER_FINGERPRINT && meta.model_id == self.model_id {
                source = Some(Source {
                    index,
                    remote: remote.then_some(path),
                });
                if meta.phase == Phase::Maintained {
                    break;
                }
            }
        }
        let Some(source) = source else {
            return Ok(false);
        };
        if let Some(root) = &source.remote {
            let cache = self.state.repo_cache(&common_dir(root)?);
            if cache != self.cache {
                store::clone_cache(&cache, &self.cache)
                    .map_err(|e| format!("copying {}: {e}", cache.display()))?;
            }
        }
        let dir = self.dest.parent().expect("worktree_index names index.db");
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut tmp = self.dest.clone().into_os_string();
        tmp.push(".seed");
        let tmp = PathBuf::from(tmp);
        remove_if_present(&tmp)?;
        let seeded = store::clone_index(&source.index, &tmp)
            .map_err(|e| format!("copying {}: {e}", source.index.display()))
            .and_then(|()| {
                // The copy starts first-index: its differing files embed
                // as stage-1 work and the worktree turns `Maintained`
                // once they are done.
                store::set_stored_phase(&tmp, Phase::FirstIndex)
                    .map_err(|e| format!("{}: {e}", tmp.display()))
            })
            .and_then(|()| match fs::hard_link(&tmp, &self.dest) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
                Err(e) => Err(format!("{}: {e}", self.dest.display())),
            });
        let removed = remove_if_present(&tmp);
        let seeded = seeded?;
        removed?;
        Ok(seeded)
    }
}

/// The canonical git common dir of the worktree at `root`, which keys its
/// repository's vector cache.
fn common_dir(root: &Path) -> Result<PathBuf, String> {
    match super::discover_worktree(root) {
        super::WorktreeDiscovery::Found(found) => spelling::canonical(&found.common_dir)
            .map_err(|e| format!("{}: {e}", found.common_dir.display())),
        super::WorktreeDiscovery::NotAWorktree => {
            Err(format!("{} is not a git worktree", root.display()))
        }
        super::WorktreeDiscovery::Fallback => {
            let output = std::process::Command::new("git")
                .arg("-C")
                .arg(root)
                .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
                .output()
                .map_err(|e| format!("git rev-parse: {e}"))?;
            if !output.status.success() {
                return Err(format!(
                    "git rev-parse --git-common-dir failed in {}: {}",
                    root.display(),
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
            let dir = OsStr::from_bytes(output.stdout.trim_ascii_end());
            spelling::canonical(Path::new(dir)).map_err(|e| format!("{}: {e}", dir.display()))
        }
    }
}

/// Removes the file at `path`; one already gone is no error.
fn remove_if_present(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// `(dev, ino)` of a file's metadata.
fn file_id(meta: &std::fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino())
}

/// The error reply for a failed retrieval.
pub(super) fn search_failure(e: &search::Error<EmbedError>) -> Event {
    let kind = match e {
        search::Error::Embed(EmbedError::Model(_)) => ErrorKind::Model,
        search::Error::Embed(EmbedError::SchedulerGone) => ErrorKind::ShuttingDown,
        search::Error::Embed(EmbedError::Writer(_)) => ErrorKind::Internal,
        _ => ErrorKind::Search,
    };
    error(kind, e.to_string())
}

/// Sends `event` unless the request's client hung up.
pub(super) async fn send(events: &mpsc::Sender<Event>, event: Event) -> bool {
    events.send(event).await.is_ok()
}

pub(super) fn error(kind: ErrorKind, message: String) -> Event {
    Event::Final(Final::Error(ErrorReport { kind, message }))
}

pub(super) fn shutting_down() -> Event {
    error(
        ErrorKind::ShuttingDown,
        "the daemon is shutting down".to_owned(),
    )
}

/// What a search's barrier and retrieval hand back.
struct Retrieved {
    /// The freshness barrier's duration, in µs.
    barrier_us: u64,
    /// The retrieval's outcome; `None` when the client hung up.
    result: Option<Result<search::Results, search::Error<EmbedError>>>,
}

/// The output-budget counter over the model's tokenizer.
pub(super) struct BudgetCounter<T: Tokens>(pub(super) Arc<T::Counter>);

impl<T: Tokens> search::TokenCounter for BudgetCounter<T> {
    fn count(&self, text: &str) -> usize {
        self.0.count(text)
    }
}

/// The `Retriever`'s embedder: query work goes to the scheduler, so the
/// ANE thread shares queries and indexing and the GPU never runs query
/// work. A `Documents` job's vectors reach the cache through the
/// repository's writer.
#[derive(Clone)]
pub(super) struct AneHandle {
    pub(super) worktree: WorktreeId,
    pub(super) repo: RepoId,
    pub(super) model_id: String,
    pub(super) sched: mpsc::Sender<SchedulerMsg>,
    /// The repository's writer: on-the-spot vectors go there, and
    /// `documents` flushes it before it returns.
    pub(super) writer: WriterHandle,
}

impl EmbedService for AneHandle {
    type Error = EmbedError;

    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn query(&self, task: QueryTask, text: String) -> Result<UnitVector, Self::Error> {
        let (reply, rx) = oneshot::channel();
        self.sched
            .send(SchedulerMsg::Query(Box::new(QueryJob {
                worktree: self.worktree,
                task,
                text,
                enqueued: Instant::now(),
                stamp: 0,
                reply,
            })))
            .await
            .map_err(|_| EmbedError::SchedulerGone)?;
        rx.await.map_err(|_| EmbedError::SchedulerGone)?
    }

    async fn queries(
        &self,
        requests: Vec<(QueryTask, String)>,
    ) -> Result<Vec<UnitVector>, Self::Error> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let (reply, rx) = oneshot::channel();
        self.sched
            .send(SchedulerMsg::Queries(Box::new(QueriesJob {
                worktree: self.worktree,
                requests,
                enqueued: Instant::now(),
                reply,
            })))
            .await
            .map_err(|_| EmbedError::SchedulerGone)?;
        rx.await.map_err(|_| EmbedError::SchedulerGone)?
    }

    async fn documents(&self, chunks: Vec<PendingChunk>) -> Result<u64, Self::Error> {
        let (reply, rx) = oneshot::channel();
        self.sched
            .send(SchedulerMsg::Documents(Box::new(DocumentsJob {
                worktree: self.worktree,
                repo: self.repo,
                chunks,
                writer: self.writer.clone(),
                enqueued: Instant::now(),
                reply,
            })))
            .await
            .map_err(|_| EmbedError::SchedulerGone)?;
        let skipped = rx.await.map_err(|_| EmbedError::SchedulerGone)??;
        // Every landed vector is with the writer: commit them for the
        // retriever's read.
        self.writer
            .flush()
            .await
            .map_err(|error| EmbedError::Writer(error.to_string()))?;
        Ok(skipped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"])
            .args(args)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    #[tokio::test]
    async fn git_head_resolves_loose_packed_detached_unborn_and_linked_worktree() {
        let tmp = tempfile::tempdir().expect("tmp");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("mkdir");
        git(&repo, &["init", "-b", "main"]);
        let git_dir = repo.join(".git");

        // Unborn branch: no commits yet.
        assert_eq!(read_head_file(&git_dir, &git_dir), HeadFile::Unborn);
        assert!(git_head(&repo, &git_dir, &git_dir).await.is_err());

        // Normal branch with a loose ref.
        fs::write(repo.join("file.rs"), "fn main() {}\n").expect("write");
        git(&repo, &["add", "file.rs"]);
        git(&repo, &["commit", "-m", "first"]);
        let first = git(&repo, &["rev-parse", "HEAD"]);
        assert_eq!(
            read_head_file(&git_dir, &git_dir),
            HeadFile::Commit(first.clone())
        );
        assert_eq!(
            git_head(&repo, &git_dir, &git_dir).await.expect("loose"),
            first
        );

        // Packed-refs (prune loose refs and also create a tag to produce peeled `^` lines).
        git(&repo, &["tag", "-a", "v1", "-m", "tag"]);
        git(&repo, &["pack-refs", "--all", "--prune"]);
        assert!(
            !git_dir.join("refs/heads/main").exists(),
            "loose ref was pruned into packed-refs"
        );
        assert_eq!(
            read_head_file(&git_dir, &git_dir),
            HeadFile::Commit(first.clone())
        );
        assert_eq!(
            git_head(&repo, &git_dir, &git_dir).await.expect("packed"),
            first
        );

        // Linked worktree on its own branch, plus a second commit on that branch.
        let linked = tmp.path().join("linked");
        git(
            &repo,
            &["worktree", "add", "-b", "feature", linked.to_str().unwrap()],
        );
        fs::write(linked.join("file.rs"), "fn main() { let _ = 1; }\n").expect("write");
        git(&linked, &["add", "file.rs"]);
        git(&linked, &["commit", "-m", "second"]);
        let second = git(&linked, &["rev-parse", "HEAD"]);
        assert_ne!(first, second);
        let linked_git_dir = git_dir.join("worktrees/linked");
        assert_eq!(
            read_head_file(&linked_git_dir, &git_dir),
            HeadFile::Commit(second.clone())
        );
        assert_eq!(
            git_head(&linked, &linked_git_dir, &git_dir)
                .await
                .expect("linked worktree"),
            second
        );

        // Linked worktree with packed refs.
        git(&linked, &["pack-refs", "--all", "--prune"]);
        assert_eq!(
            read_head_file(&linked_git_dir, &git_dir),
            HeadFile::Commit(second.clone())
        );

        // Detached HEAD on linked worktree.
        git(&linked, &["checkout", "--detach", &first]);
        assert_eq!(
            read_head_file(&linked_git_dir, &git_dir),
            HeadFile::Commit(first.clone())
        );
        assert_eq!(
            git_head(&linked, &linked_git_dir, &git_dir)
                .await
                .expect("detached"),
            first
        );
    }

    #[test]
    fn read_head_file_handles_symref_chains_sha256_and_reftable_fallback() {
        let tmp = tempfile::tempdir().expect("tmp");
        let git_dir = tmp.path().join("git");
        fs::create_dir_all(git_dir.join("refs/heads")).expect("mkdir");
        let sha256 = "a".repeat(64);
        fs::write(git_dir.join("refs/heads/target"), format!("{sha256}\n")).expect("write");
        fs::write(git_dir.join("refs/heads/alias"), "ref: refs/heads/target\n").expect("write");
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/alias\n").expect("write");
        assert_eq!(read_head_file(&git_dir, &git_dir), HeadFile::Commit(sha256));

        // Symbolic ref cycle falls back cleanly instead of looping forever.
        fs::write(git_dir.join("refs/heads/a"), "ref: refs/heads/b\n").expect("write");
        fs::write(git_dir.join("refs/heads/b"), "ref: refs/heads/a\n").expect("write");
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/a\n").expect("write");
        assert_eq!(read_head_file(&git_dir, &git_dir), HeadFile::Fallback);

        // Reftable sentinel `refs/heads/.invalid` falls back to `git`.
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/.invalid\n").expect("write");
        assert_eq!(read_head_file(&git_dir, &git_dir), HeadFile::Fallback);

        // Reftable config extension with missing loose ref falls back to `git`.
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/unpacked\n").expect("write");
        fs::write(
            git_dir.join("config"),
            "[extensions]\n\trefStorage = reftable\n",
        )
        .expect("write");
        assert_eq!(read_head_file(&git_dir, &git_dir), HeadFile::Fallback);
    }
}
