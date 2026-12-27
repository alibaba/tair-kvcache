# Process extensions

The master entry point calls `CommandLine::Run`, which passes a factory for
`MasterWorker` to the shared `CommandLine::RunWorker` function.
`RunWorker` parses arguments and configuration, sets up logging and signal handling,
and drives the worker through initialization, startup and shutdown.
`MasterWorker` owns the `Server` and its `ProcessExtension`. The default extension
factory returns a no-op implementation.

The interface is in `src/master/service/process_extension.h`. An extension
implements `Start(context)` and `Stop() noexcept`. The context contains the
configuration filename and command-line overrides. Extension-specific parsing,
dependencies and configuration semantics belong to the selected implementation,
not to `ServerConfig` or the storage manager. An embedding application can also
provide an extension to the `CommandLine` constructor.

Two optional callbacks expose the Server's metrics registry to the extension:
`OnServerReady(std::shared_ptr<MetricsRegistry>)` is called after successful
Server initialization and before `Server::Start`, so an extension can publish
its own metrics into the same registry the Server exports; `OnServerShutdown()`
is called after the Server has been stopped and joined but before it is
destroyed, so the extension must release registry references and stop writing
there. Both default to no-op. The registry is owned by the Server; the
extension only borrows it while the Server is alive. The callbacks are not
guaranteed to be paired: `OnServerShutdown()` runs whenever a Server object
was created, including when `Server::Init` fails and `OnServerReady()` was
never called, so implementations must tolerate a never-acquired registry
there (release nothing / stop writing unconditionally).

A separate executable can call `CommandLine::RunWorker` with its own configuration
and worker factory. The master entry point supplies the extension when it constructs
`MasterWorker`. This keeps extension startup and metrics callbacks specific to the master.

The master follows this lifecycle.

1. Parse the normal arguments/configuration, daemonize if requested, initialize logging.
2. Construct `MasterWorker` with the supplied extension or the one returned by `CreateProcessExtension()`, then start the extension.
3. Create the Server and pass it the result of `LeaderEligibility()` before
   `Server::Init`. After initialization succeeds, pass the metrics registry to
   the extension via `OnServerReady` and start the Server. The runner then
   waits for a termination signal.
4. Stop and join the Server, call `OnServerShutdown` so the extension releases
   registry references, then destroy the Server, including active election callbacks.
5. Stop and destroy the extension, then destroy logging.

Failed or throwing extension startup prevents Server initialization and still
calls `Stop`. Server initialization/start failure uses the same cleanup order.
A throwing `OnServerReady` is treated as startup failure and follows that order.
A throwing `OnServerShutdown` is contained and logged by the host; the remaining
teardown (Server destruction, extension `Stop`, logger destruction) still runs.
`Stop` must drain outstanding work, tolerate partial startup and repeated calls,
and must not throw. The host serializes lifecycle calls. Extensions must not
daemonize or install process signal handlers. Shard leadership changes and
individual storage lifetimes do not start or stop the process extension.

Termination signal handlers only record a request; the normal Run thread
shuts down and joins the Server before resource destruction. A
termination request received during extension startup is retained until Server
startup completes. This does not cancel an extension blocked inside `Start`;
implementations should bound their own initialization operations.

## Redis leader eligibility

`ProcessExtension::LeaderEligibility() const` returns a
`std::function<uint64_t()>`. The default empty function leaves Redis election
independent of the extension. The Server still checks its local lease deadline.
Other coordination backends ignore the callback.

Use this callback when leadership depends on another service's readiness.
Return zero while the dependency is unavailable. The Server can still discover
another leader. During an uninterrupted period of eligibility, return the same
positive value. Choose a fresh value each time eligibility resumes, even if
the interruption was shorter than the polling interval. A change from one
positive value to another invalidates the previous term.

Election and request threads can call the function concurrently, including
while holding locks. Read local state without blocking or calling back into
the Server. The function can outlive the Server. For example, capture a weak
reference to the dependency and return zero if the reference has expired.

The Server checks the term before publishing each batch of completed writes
and before acknowledging success. Losing eligibility can leave earlier batches
visible. A failed response does not imply that every batch was rolled back.
The local check cannot cancel a command already sent to storage.

## Build and test

An embedding Bazel root selects its implementation with
`--@kv_cache_manager//src/master/service:process_extension_impl=//extensions:process_extension`.
The selected target implements the factory declared by `process_extension.h` and
depends only on the public interface target, not on the full service library.
This preserves the shared main function and avoids a dependency cycle.

The public build never imports build files from the embedding repository. Hosts
that link a static TLS implementation may set `--define=server_hide_tls_symbols=true`
on Linux to hide the bundled TLS archive symbols from dynamically loaded clients.
See [Build dependencies](build_dependencies.md) for workspace and factory configuration.

Rebuild the extension together with the Server when the C++ interface changes.
The lifecycle tests under `//src/master/service/test` include
`ProcessExtensionTest`, `CommandLineTest`, `ServerConfigTest`,
`ServerEventPublisherTest` and `ServerLifecycleTest`.
`//src/master/config/test:leader_elector_reconcile_test` covers eligibility
changes during acquisition and after promotion.
