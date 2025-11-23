"""
安全、高性能的 FastAPI 请求日志中间件
- 使用 BaseHTTPMiddleware 安全处理请求体
- 自动跳过大文件上传（multipart/form-data）的日志记录
- 支持链路追踪（Trace ID）
- 使用 loguru 异步写入结构化日志
- 避免内存溢出和事件循环阻塞
"""

import os
import typing
from contextvars import ContextVar
from datetime import datetime
from time import perf_counter

import shortuuid
from fastapi import Request
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from starlette.types import ASGIApp
from user_agents import parse
from urllib.parse import parse_qs


# =============== 全局上下文变量 ===============
_request_var: ContextVar[Request] = ContextVar("_request_var")
def get_current_request() -> Request:
    """在任意异步函数中安全获取当前请求对象"""
    return _request_var.get()


# =============== 日志初始化 ===============
def _setup_loguru(log_dir: str):
    """初始化 loguru 日志系统"""
    os.makedirs(log_dir, exist_ok=True)

    info_log = os.path.join(log_dir, "info_{time:YYYYMMDD}.log")
    error_log = os.path.join(log_dir, "error_{time:YYYYMMDD}.log")

    # 控制台输出格式
    logger.configure(handlers=[{
        "sink": "stdout",
        "format": "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | {message}"
    }])

    # 错误日志（异步、按天轮转）
    logger.add(
        error_log,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
        rotation="00:00",
        encoding="utf-8",
        level="ERROR",
        enqueue=True,
        backtrace=True,
        diagnose=True,
    )

    # 信息日志（异步、按天轮转）
    logger.add(
        info_log,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
        rotation="00:00",
        encoding="utf-8",
        level="INFO",
        enqueue=True,
    )


# =============== 安全日志记录函数 ===============
async def _log_request_event(event_type: str, msg: dict = None, remarks: str = ""):
    """
    在任意位置调用此函数可记录带 trace_id 的链路日志
    """
    try:
        req = get_current_request()
        if not hasattr(req.state, "traceid"):
            return
    except LookupError:
        return  # 无当前请求上下文

    trace_id = req.state.traceid
    index = getattr(req.state, "trace_index", 0) + 1
    req.state.trace_index = index

    log_entry = {
        "traceid": trace_id,
        "trace_index": index,
        "event_type": event_type,
        "ts": datetime.utcnow().isoformat(),
    }
    if msg:
        log_entry["msg"] = msg
    if remarks:
        log_entry["remarks"] = remarks

    try:
        # 假设你有 json_helper，若没有可用 json.dumps 替代
        try:
            from utils import json_helper
            log_str = json_helper.dict_to_json_ensure_ascii(log_entry)
        except ImportError:
            import json
            log_str = json.dumps(log_entry, ensure_ascii=False, default=str)
        logger.info(log_str)
    except Exception as e:
        logger.warning(f"Failed to log trace {trace_id}: {e}")


# =============== 中间件核心类 ===============
class RequestLoggerMiddleware(BaseHTTPMiddleware):
    """
    FastAPI 请求日志中间件
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        log_dir: str = "./logs",
        record_user_agent: bool = False,
        record_headers: typing.Optional[typing.List[str]] = None,
        skip_paths: typing.Optional[typing.List[str]] = None,
    ):
        """
        :param app: ASGI 应用
        :param log_dir: 日志存储目录
        :param record_user_agent: 是否解析并记录 User-Agent
        :param record_headers: 要记录的请求头字段列表，如 ["X-Request-ID"]
        :param skip_paths: 不记录日志的路径前缀或完整路径，如 ["/health", "/static"]
        """
        super().__init__(app)
        self.log_dir = log_dir
        self.record_user_agent = record_user_agent
        self.record_headers = record_headers or []
        self.skip_paths = skip_paths or ["/favicon.ico", "/docs", "/redoc", "/openapi.json"]

        _setup_loguru(log_dir)

    def _should_skip(self, request: Request) -> bool:
        """判断是否应跳过日志记录"""
        path = request.url.path
        for skip in self.skip_paths:
            if path == skip or path.startswith(skip + "/"):
                return True
        return False

    def _is_file_upload(self, request: Request) -> bool:
        """判断是否为文件上传请求（避免读取大 body）"""
        ct = request.headers.get("content-type", "").lower()
        return "multipart/form-data" in ct or "application/octet-stream" in ct

    async def _extract_request_data(self, request: Request) -> dict:
        """安全提取请求数据（跳过大文件）"""
        data = {
            "method": request.method,
            "url": str(request.url),
            "path": request.url.path,
            "ip": getattr(request.client, "host", "unknown"),
            "query_params": dict(parse_qs(str(request.query_params))),
        }

        # 记录指定 headers
        if self.record_headers:
            data["headers"] = {
                k: request.headers.get(k) for k in self.record_headers
            }

        # User-Agent 解析（可选）
        if self.record_user_agent:
            ua_str = request.headers.get("user-agent", "")
            if ua_str:
                try:
                    ua = parse(ua_str)
                    data["user_agent"] = {
                        "browser": f"{ua.browser.family} {ua.browser.version_string}",
                        "os": f"{ua.os.family} {ua.os.version_string}",
                        "device": {
                            "family": ua.device.family,
                            "brand": ua.device.brand,
                            "model": ua.device.model,
                        },
                    }
                except Exception:
                    data["user_agent"] = {"error": "parse_failed"}

        # 跳过大文件请求的 body/form
        if self._is_file_upload(request):
            data["body"] = "[skipped: file upload]"
            data["form_data"] = "[skipped: file upload]"
        else:
            # 尝试获取原始 body
            try:
                body_bytes = await request.body()
                if body_bytes:
                    try:
                        data["body"] = await request.json()
                    except:
                        try:
                            data["body"] = body_bytes.decode("utf-8")
                        except:
                            data["body"] = body_bytes.decode("latin1", errors="replace")
            except Exception:
                data["body"] = None

            # 尝试获取 form 数据
            try:
                form = await request.form()
                if form:
                    data["form_data"] = {k: str(v) for k, v in form.items()}
            except Exception:
                data["form_data"] = None

        return data

    async def dispatch(self, request: Request, call_next) -> Response:
        # 跳过不需要记录的路径
        if self._should_skip(request):
            return await call_next(request)

        # 生成 trace ID
        request.state.traceid = shortuuid.uuid()
        request.state.start_time = perf_counter()

        # 绑定请求到上下文
        token = _request_var.set(request)

        try:
            # 记录请求日志
            log_data = await self._extract_request_data(request)
            await _log_request_event("request", msg=log_data)

            # 调用下游应用
            response = await call_next(request)
            return response

        finally:
            # 清理上下文
            _request_var.reset(token)


# =============== 便捷导出 ===============
__all__ = ["RequestLoggerMiddleware", "_log_request_event", "get_current_request"]