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
not to `ServerConfig` or the storage manager. An extension may also override
`CreateServiceExtensions()` to return one or more
per-`Server` `ServiceExtension` instances (`src/master/service/service_extension.h`)
that attach additional gRPC/HTTP services sharing the Server's primary ports,
`AsyncGrpcDispatcher` completion-queue pollers, and `ServiceRequestExecutor`.
An embedding application can also provide an extension to the `CommandLine`
constructor, or call `Server::AddServiceExtension` before `Server::Init`. Registration
returns `false` for a null extension or once initialization or shutdown has begun.

For gRPC, register a generated `AsyncService` on the builder and use
`AsyncGrpcDispatcher::BindUnaryRequest` to bind each unary receive before
calling `RegisterUnaryMethod`. The dispatcher waits for all service extensions
to start and drains calls during shutdown. Native synchronous and callback
services can receive calls at `BuildAndStart()` and must handle their own
readiness and draining.

For HTTP, follow `MetaServiceHttp`. Register static POST routes with
`GetHandler` or `GetArenaHandler` to decode JSON into the same protobuf messages.
Keep the adapter alive for the Server's lifetime and merge its routes with
`MergeFrom` in `RegisterHttpHandlers`. Extension routes return HTTP 503 until
all service extensions have started.

For both `async_run` and `DispatchAsyncHttpRequest`, finish accessing borrowed
arguments before the first completion call or the release of the last callback
copy. The executor bounds queued work only. Extensions that offload work should
limit their own in-flight operations. Pending callbacks must be able to finish
before `ServiceExtension::Stop()`, which runs only after the executor drains.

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

1. `RunWorker` parses arguments, exiting early for `-h` or `-v`. It then calls
   `ServerConfig::Parse`, optionally forks via `daemon(1, 1)`, initializes logging
   and installs signal handlers.
2. The worker factory uses the supplied extension or calls `CreateProcessExtension()`
   to construct `MasterWorker`. Its `Init` calls `ProcessExtension::Start()`.
3. After startup succeeds, the worker creates the Server, calls `CreateServiceExtensions()`
   and registers each extension before calling `Server::Init()`.
4. After successful initialization, pass the metrics registry to `OnServerReady`
   and start the Server. The runner then waits for a termination signal.
5. Stop and join the Server, call `OnServerShutdown` so the extension releases
   registry references, then destroy the Server, including active election callbacks.
6. Stop and destroy the extension, then destroy logging.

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

An embedding Bazel root selects its implementation with
`--@kv_cache_manager//src/master/service:process_extension_impl=//extensions:process_extension`.
The selected target implements the factory declared by `process_extension.h` and
depends only on the public interface target, not on the full service library.
This preserves the shared main function and avoids a dependency cycle.

The public build never imports build files from the embedding repository. Hosts
that link a static TLS implementation may set `--define=server_hide_tls_symbols=true`
on Linux to hide the bundled TLS archive symbols from dynamically loaded clients.
See [Build dependencies](build_dependencies.md) for workspace and factory configuration.

Regression targets: `ProcessExtensionTest`, `ServiceExtensionTest`,
`CommandLineTest`, `ServerConfigTest`, and `ServerEventPublisherTest` under
`//src/master/service/test`.
