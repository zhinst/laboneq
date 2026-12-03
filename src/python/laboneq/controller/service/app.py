# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application for the remote controller service.

This module provides the main FastAPI application factory and configuration.

Example:
    Creating and running the app::

        from laboneq.controller.service import create_app

        app = create_app()
        # Run with uvicorn: uvicorn.run(app, host="0.0.0.0", port=8080)
"""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import (
    APIRouter,
    FastAPI,
    Request,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from laboneq import __version__
from laboneq.controller.api.commons import AUTH_HEADER, AUTH_SCHEME
from laboneq.controller.constants import (
    CALLBACK_CHANNEL_ABSENCE_TIMEOUT_S,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_HEADER,
    SERVICE_SHUTDOWN_TIMEOUT_S,
)
from laboneq.controller.service.controller_container import ControllerContainer
from laboneq.controller.service.models import (
    ErrorBody,
    ErrorCode,
    ErrorResponse,
    ReadyzResponse,
)
from laboneq.controller.service.routes import ServiceError, router

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from fastapi import Response

    from laboneq.data.instrument_topology import InstrumentTopology
    from laboneq.dsl.device import DeviceSetup

logger = logging.getLogger(__name__)


# =============================================================================
# Root-level health probes (not versioned; guarded like every other route)
# =============================================================================

health_router = APIRouter(tags=["health"])


@health_router.get("/livez")
async def livez() -> dict[str, str]:
    """Liveness probe — always returns 200 if the process is up."""
    return {"status": "ok"}


@health_router.get(
    "/readyz",
    response_model=ReadyzResponse,
    responses={503: {"model": ReadyzResponse, "description": "Not ready"}},
)
async def readyz(request: Request) -> Response:
    """Readiness probe — 200 when the server can accept experiments, 503 otherwise.

    The ``hardware`` check gives the reason the hardware cannot run experiments,
    e.g. an unreachable ZQCS system or one that is not coherent.
    """
    controller_container: ControllerContainer = request.app.state.controller_container
    hardware_not_ready = await controller_container.get_not_ready_reason()
    # TODO: surface queue-depth limits / backpressure signals once defined.
    checks: dict[str, str] = {
        "queue": "ok",
        "hardware": "ok" if hardware_not_ready is None else hardware_not_ready,
    }
    all_ok = hardware_not_ready is None

    body = ReadyzResponse(
        status="ok" if all_ok else "unavailable",
        checks=checks,
    )
    return JSONResponse(
        content=body.model_dump(),
        status_code=status.HTTP_200_OK
        if all_ok
        else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


def create_app(
    neartime_callbacks: dict[str, Callable[..., Any]] | None = None,
    enable_cors: bool = True,
    device_setup: DeviceSetup | None = None,
    dataserver: tuple[str, str] | None = None,
    do_emulation: bool = False,
    reset_devices: bool = False,
    instrument_topology: InstrumentTopology | None = None,
    public_url: str | None = None,
    auth_token: str | None = None,
    channel_absence_timeout_s: float = CALLBACK_CHANNEL_ABSENCE_TIMEOUT_S,
    max_concurrent_experiments: int = 1,
) -> FastAPI:
    """Create the FastAPI application.

    Args:
        neartime_callbacks: Pre-registered near-time callbacks.
        enable_cors: Whether to enable CORS middleware.
        device_setup: Explicit :class:`~laboneq.dsl.device.DeviceSetup`.
            ``None`` enables auto-discovery from *dataserver* instead.
        dataserver: ``(host, port)`` of the hardware server (SCM).
        do_emulation: Run in emulation mode (no real hardware); requires device_setup.
        reset_devices: Reset hardware on the first connection.
        public_url: Base URL under which clients reach this service, e.g.
            ``https://lab.example.com/laboneq``.  Overrides the address derived
            from the request and its forwarded headers, which is what the
            instrument topology advertises as the dispatch address (see
            `laboneq.controller.service.advertised_url`).  Needed only when the
            service sits behind a proxy that forwards no ``Forwarded`` or
            ``X-Forwarded-*`` headers.
        auth_token: Secret every request must present as
            ``Authorization: Bearer <token>``. ``None`` serves every caller that
            can reach the port.
        channel_absence_timeout_s: Fail a run whose client callback channel
            stays detached longer than this many seconds.
        max_concurrent_experiments: How many experiments of different clients
            run at the same time, each over its own connection to the
            instruments. Above 1, the callbacks in *neartime_callbacks* can
            run for several experiments at once, as `laboneq.controller.service`
            describes.

    Returns:
        Configured FastAPI application. If the application fails to start up,
            the reason is left in ``app.state.startup_error``, which is ``None``
            otherwise.

    Example:
        Basic usage::

            app = create_app()

        With pre-registered callbacks::

            def my_callback(runtime_context, value):
                pass


            app = create_app(neartime_callbacks={"my_callback": my_callback})
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Manage application lifecycle.

        Connects to hardware on startup.  If connecting fails, the service
        starts anyway.  Records a failure that aborts startup in
        `app.state.startup_error`.  An ASGI server only logs the exception and
        exits, so whoever started the server would not see it otherwise.

        On shutdown, drops the queued experiments, waits up to
        `SERVICE_SHUTDOWN_TIMEOUT_S` for the running ones to end and stops those
        that have not, and disconnects from the instruments. Waits for each
        running synchronous near-time callback to return, regardless of
        `SERVICE_SHUTDOWN_TIMEOUT_S`. Logs a failure during shutdown.
        """
        logger.info("Starting LabOne Q Controller Service v%s", __version__)
        try:
            app.state.controller_container = await ControllerContainer.create(
                neartime_callbacks=neartime_callbacks,
                device_setup=device_setup,
                dataserver=dataserver,
                do_emulation=do_emulation,
                reset_devices=reset_devices,
                instrument_topology=instrument_topology,
                channel_absence_timeout_s=channel_absence_timeout_s,
                max_concurrent_experiments=max_concurrent_experiments,
            )
        except BaseException as exc:
            app.state.startup_error = exc
            raise
        yield
        try:
            await app.state.controller_container.aclose(SERVICE_SHUTDOWN_TIMEOUT_S)
        except Exception:
            logger.exception("Disconnecting from the instruments failed")

    app = FastAPI(
        title="LabOne Q Controller Service",
        description="Remote controller service for LabOne Q quantum computing experiments",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.state.public_url = public_url
    app.state.auth_token = auth_token
    app.state.startup_error = None

    @app.exception_handler(ServiceError)
    async def _handle_service_error(
        _request: Request, exc: ServiceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.body.model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Convert FastAPI's 422 validation errors into our 400 error envelope."""
        body = ErrorResponse(
            error=ErrorBody(
                code=ErrorCode.INVALID_EXPERIMENT_PAYLOAD.value,
                message=f"Request validation failed: {exc}",
            )
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=body.model_dump(),
        )

    # Add CORS middleware if enabled; for now, we are very permissive.
    # Note: allow_credentials is deliberately False — the CORS spec forbids
    # combining credentials=true with allow_origins=["*"].  This sits inside
    # the auth middleware below, so a preflight OPTIONS on a token-guarded app
    # gets a 401 with no CORS headers rather than a real answer.
    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Registered ahead of `add_server_headers` below, which makes it the inner
    # of the two: Starlette builds its stack so that the earliest-registered
    # middleware ends up innermost. A rejected request therefore still travels
    # back out through the header middleware and identifies the server.
    if auth_token is not None:
        if not auth_token:
            raise ValueError(
                "auth_token must be a non-empty secret, or None to install no check."
            )
        expected_token = auth_token.encode()

        @app.middleware("http")
        async def require_auth_token(
            request: Request, call_next: Callable[[Request], Awaitable[Response]]
        ) -> Response:
            scheme, _, credentials = request.headers.get(AUTH_HEADER, "").partition(" ")
            # The scheme is not a secret, so it may be compared directly; the
            # credentials are compared as bytes, because compare_digest raises
            # on a non-ASCII str and the header holds whatever the caller sent.
            if scheme.lower() != AUTH_SCHEME.lower() or not hmac.compare_digest(
                credentials.encode(), expected_token
            ):
                body = ErrorResponse(
                    error=ErrorBody(
                        code=ErrorCode.UNAUTHORIZED.value,
                        message=(
                            f"This service serves only callers presenting its "
                            f"token as '{AUTH_HEADER}: {AUTH_SCHEME} <token>'."
                        ),
                    )
                )
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content=body.model_dump(),
                    headers={"WWW-Authenticate": AUTH_SCHEME},
                )
            return await call_next(request)

    # inject server identification headers on every response.
    _server_version = __version__

    @app.middleware("http")
    async def add_server_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-LabOneQ-Server-Version"] = _server_version
        response.headers[PROTOCOL_VERSION_HEADER] = PROTOCOL_VERSION
        response.headers["Accept-Post"] = "application/json"
        return response

    # Root-level health probes (no prefix)
    app.include_router(health_router)

    # Include API routes (all versioned under /v1)
    app.include_router(router, prefix="/v1")

    return app
