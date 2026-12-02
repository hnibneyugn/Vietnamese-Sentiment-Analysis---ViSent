"""Mô-đun tích hợp MLflow Tracking & Model Registry qua REST API chuẩn 2.0 và Artifact Proxy (Module 6 & 7)."""

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

DEFAULT_EXPERIMENT_NAME = "visent-sentiment"
DEFAULT_MODEL_NAME = "visent-sentiment"
DEFAULT_DVC_LOCK_PATH = Path("dvc.lock")
DEFAULT_RAW_DVC_PATH = Path("data/raw/reviews_sample.csv.dvc")


@dataclass(frozen=True)
class MlflowRunInfo:
    """Thông tin định danh của một lần chạy thực nghiệm (Run) trên MLflow."""

    experiment_id: str
    run_id: str
    run_name: str
    artifact_uri: str


@dataclass(frozen=True)
class RegisteredModelVersion:
    """Thông tin một phiên bản mô hình đã đăng ký trong MLflow Model Registry."""

    name: str
    version: str
    run_id: str
    source: str
    status: str = "READY"
    aliases: tuple[str, ...] = ()


def _parse_model_version(raw: dict[str, object]) -> RegisteredModelVersion:
    """Chuyển đổi dict phản hồi model_version từ MLflow thành RegisteredModelVersion."""
    raw_aliases = raw.get("aliases", [])
    aliases_tuple = (
        tuple(str(item) for item in raw_aliases)
        if isinstance(raw_aliases, list)
        else ()
    )
    return RegisteredModelVersion(
        name=str(raw.get("name", "")),
        version=str(raw.get("version", "")),
        run_id=str(raw.get("run_id", "")),
        source=str(raw.get("source", "")),
        status=str(raw.get("status", "READY")),
        aliases=aliases_tuple,
    )


def extract_dvc_data_hash(
    dvc_lock_path: Path = DEFAULT_DVC_LOCK_PATH,
    raw_dvc_path: Path = DEFAULT_RAW_DVC_PATH,
) -> str:
    """Trích xuất mã băm MD5 phiên bản dữ liệu từ dvc.lock hoặc file .dvc."""
    if dvc_lock_path.exists():
        raw_lock = yaml.safe_load(dvc_lock_path.read_text(encoding="utf-8"))
        if isinstance(raw_lock, dict):
            stages = raw_lock.get("stages")
            if isinstance(stages, dict):
                train_stage = stages.get("train")
                if isinstance(train_stage, dict):
                    deps = train_stage.get("deps")
                    if isinstance(deps, list):
                        for item in deps:
                            if isinstance(item, dict) and str(
                                item.get("path", "")
                            ).endswith(".csv"):
                                md5_val = item.get("md5")
                                if isinstance(md5_val, str) and md5_val:
                                    return md5_val

    if raw_dvc_path.exists():
        raw_dvc = yaml.safe_load(raw_dvc_path.read_text(encoding="utf-8"))
        if isinstance(raw_dvc, dict):
            outs = raw_dvc.get("outs")
            if isinstance(outs, list) and outs:
                first_out = outs[0]
                if isinstance(first_out, dict):
                    md5_val = first_out.get("md5")
                    if isinstance(md5_val, str) and md5_val:
                        return md5_val

    return "unknown"


class MlflowTracker:
    """Client giao tiếp với MLflow Tracking & Model Registry qua REST API 2.0."""

    def __init__(self, tracking_uri: str) -> None:
        """Khởi tạo tracker với địa chỉ MLflow Server (ví dụ: http://localhost:5001)."""
        cleaned = tracking_uri.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(
                f"tracking_uri phải bắt đầu bằng http:// hoặc https://: {tracking_uri}"
            )
        self.tracking_uri = cleaned

    def _request_json(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Gửi HTTP request JSON tới MLflow REST API và trả về dict phản hồi."""
        url = f"{self.tracking_uri}{endpoint}"
        data_bytes: bytes | None = None
        headers: dict[str, str] = {"Accept": "application/json"}
        if payload is not None:
            data_bytes = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(
            url=url, data=data_bytes, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_body = resp.read().decode("utf-8")
                if not raw_body.strip():
                    return {}
                parsed = json.loads(raw_body)
                return (
                    cast(dict[str, object], parsed) if isinstance(parsed, dict) else {}
                )
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Lỗi MLflow API ({exc.code}) tại {endpoint}: {error_body}"
            ) from exc

    def get_or_create_experiment(
        self, experiment_name: str = DEFAULT_EXPERIMENT_NAME
    ) -> str:
        """Lấy experiment_id theo tên hoặc tạo mới nếu chưa tồn tại trên MLflow."""
        encoded_name = urllib.parse.quote(experiment_name, safe="")
        try:
            res = self._request_json(
                "GET",
                f"/api/2.0/mlflow/experiments/get-by-name?experiment_name={encoded_name}",
            )
            exp = res.get("experiment")
            if isinstance(exp, dict) and "experiment_id" in exp:
                return str(exp["experiment_id"])
        except RuntimeError as exc:
            if "(404)" not in str(exc) and "RESOURCE_DOES_NOT_EXIST" not in str(exc):
                raise

        create_res = self._request_json(
            "POST",
            "/api/2.0/mlflow/experiments/create",
            {"name": experiment_name},
        )
        return str(create_res["experiment_id"])

    def start_run(
        self,
        experiment_id: str,
        run_name: str,
        tags: dict[str, str] | None = None,
    ) -> MlflowRunInfo:
        """Tạo một Run mới trong Experiment và trả về thông tin MlflowRunInfo."""
        tag_list: list[dict[str, str]] = [{"key": "mlflow.runName", "value": run_name}]
        if tags:
            for k, v in tags.items():
                tag_list.append({"key": str(k), "value": str(v)})

        res = self._request_json(
            "POST",
            "/api/2.0/mlflow/runs/create",
            {
                "experiment_id": experiment_id,
                "run_name": run_name,
                "start_time": int(time.time() * 1000),
                "tags": tag_list,
            },
        )
        run_obj = cast(dict[str, object], res.get("run", {}))
        info_obj = cast(dict[str, object], run_obj.get("info", {}))
        return MlflowRunInfo(
            experiment_id=experiment_id,
            run_id=str(info_obj["run_id"]),
            run_name=run_name,
            artifact_uri=str(info_obj.get("artifact_uri", "")),
        )

    def log_batch(
        self,
        run_id: str,
        params: dict[str, str | int | float] | None = None,
        metrics: dict[str, float | int] | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Ghi hàng loạt siêu tham số (params), chỉ số (metrics) và nhãn (tags) vào Run."""
        now_ms = int(time.time() * 1000)
        param_list = (
            [{"key": str(k), "value": str(v)} for k, v in params.items()]
            if params
            else []
        )
        metric_list = (
            [
                {
                    "key": str(k),
                    "value": float(v),
                    "timestamp": now_ms,
                    "step": 0,
                }
                for k, v in metrics.items()
            ]
            if metrics
            else []
        )
        tag_list = (
            [{"key": str(k), "value": str(v)} for k, v in tags.items()] if tags else []
        )

        self._request_json(
            "POST",
            "/api/2.0/mlflow/runs/log-batch",
            {
                "run_id": run_id,
                "params": param_list,
                "metrics": metric_list,
                "tags": tag_list,
            },
        )

    def log_artifact(
        self,
        run_info: MlflowRunInfo,
        local_path: Path,
        artifact_subpath: str | None = None,
        max_retries: int = 3,
        retry_delay_sec: float = 2.0,
    ) -> None:
        """Tải file artifact lên S3/MinIO theo dạng stream kèm retry khi đứt kết nối tạm thời."""
        if not local_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file artifact để tải lên: {local_path}"
            )

        target_name = (
            artifact_subpath.strip("/") if artifact_subpath else local_path.name
        )
        prefix = f"{run_info.experiment_id}/{run_info.run_id}/artifacts"
        if run_info.artifact_uri.startswith("mlflow-artifacts:/"):
            extracted = run_info.artifact_uri.removeprefix("mlflow-artifacts:/").strip(
                "/"
            )
            if extracted:
                prefix = extracted

        upload_url = f"{self.tracking_uri}/api/2.0/mlflow-artifacts/artifacts/{prefix}/{target_name}"
        file_size = local_path.stat().st_size
        attempts = max(1, max_retries)
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                with local_path.open("rb") as fh:
                    req = urllib.request.Request(
                        url=upload_url,
                        data=fh,
                        headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Length": str(file_size),
                            "Connection": "close",
                        },
                        method="PUT",
                    )
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        resp.read()
                return
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Lỗi tải artifact ({exc.code}) lên {upload_url}: {error_body}"
                ) from exc
            except (
                http.client.HTTPException,
                urllib.error.URLError,
                ConnectionError,
                TimeoutError,
            ) as exc:
                last_exc = exc
                if attempt < attempts and retry_delay_sec > 0:
                    time.sleep(retry_delay_sec * attempt)

        raise RuntimeError(
            f"Lỗi kết nối khi tải artifact '{local_path.name}' lên {upload_url} sau {attempts} lần thử: {last_exc}"
        ) from last_exc

    def end_run(self, run_id: str, status: str = "FINISHED") -> None:
        """Đóng Run trên MLflow với trạng thái hoàn tất (FINISHED hoặc FAILED)."""
        self._request_json(
            "POST",
            "/api/2.0/mlflow/runs/update",
            {
                "run_id": run_id,
                "status": status,
                "end_time": int(time.time() * 1000),
            },
        )

    def get_run_metrics(self, run_id: str) -> dict[str, float]:
        """Lấy toàn bộ chỉ số metrics (khóa -> giá trị thực) của một Run trên MLflow."""
        encoded_run = urllib.parse.quote(run_id, safe="")
        res = self._request_json(
            "GET",
            f"/api/2.0/mlflow/runs/get?run_id={encoded_run}",
        )
        run_obj = res.get("run")
        if not isinstance(run_obj, dict):
            return {}
        data_obj = run_obj.get("data")
        if not isinstance(data_obj, dict):
            return {}
        raw_metrics = data_obj.get("metrics")
        if not isinstance(raw_metrics, list):
            return {}

        metrics: dict[str, float] = {}
        for item in raw_metrics:
            if isinstance(item, dict) and "key" in item and "value" in item:
                raw_val = item["value"]
                if isinstance(raw_val, int | float | str):
                    metrics[str(item["key"])] = float(raw_val)
        return metrics

    def get_or_create_registered_model(
        self, model_name: str = DEFAULT_MODEL_NAME
    ) -> str:
        """Lấy tên Registered Model hoặc tạo mới nếu chưa tồn tại trong Model Registry."""
        encoded_name = urllib.parse.quote(model_name, safe="")
        try:
            res = self._request_json(
                "GET",
                f"/api/2.0/mlflow/registered-models/get?name={encoded_name}",
            )
            rm = res.get("registered_model")
            if isinstance(rm, dict) and "name" in rm:
                return str(rm["name"])
        except RuntimeError as exc:
            if "(404)" not in str(exc) and "RESOURCE_DOES_NOT_EXIST" not in str(exc):
                raise

        create_res = self._request_json(
            "POST",
            "/api/2.0/mlflow/registered-models/create",
            {"name": model_name},
        )
        created = create_res.get("registered_model")
        if isinstance(created, dict) and "name" in created:
            return str(created["name"])
        return model_name

    def register_model_version(
        self,
        model_name: str,
        run_id: str,
        source: str,
        tags: dict[str, str] | None = None,
        description: str | None = None,
    ) -> RegisteredModelVersion:
        """Đăng ký một phiên bản mô hình mới vào MLflow Model Registry từ một Run."""
        self.get_or_create_registered_model(model_name)
        payload: dict[str, object] = {
            "name": model_name,
            "source": source,
            "run_id": run_id,
        }
        if tags:
            payload["tags"] = [
                {"key": str(k), "value": str(v)} for k, v in tags.items()
            ]
        if description:
            payload["description"] = description

        res = self._request_json(
            "POST",
            "/api/2.0/mlflow/model-versions/create",
            payload,
        )
        mv_obj = cast(dict[str, object], res.get("model_version", {}))
        return _parse_model_version(mv_obj)

    def set_model_alias(self, model_name: str, alias: str, version: str) -> None:
        """Gán alias (ví dụ: staging, production) trỏ tới một phiên bản mô hình."""
        clean_alias = alias.strip().lower()
        if not clean_alias:
            raise ValueError("Tên alias không được rỗng.")
        self._request_json(
            "POST",
            "/api/2.0/mlflow/registered-models/alias",
            {
                "name": model_name,
                "alias": clean_alias,
                "version": str(version),
            },
        )

    def get_model_version_by_alias(
        self, model_name: str, alias: str
    ) -> RegisteredModelVersion | None:
        """Tra cứu phiên bản mô hình đang giữ alias chỉ định (trả None nếu chưa có)."""
        clean_alias = alias.strip().lower()
        if not clean_alias:
            raise ValueError("Tên alias không được rỗng.")
        encoded_name = urllib.parse.quote(model_name, safe="")
        encoded_alias = urllib.parse.quote(clean_alias, safe="")
        try:
            res = self._request_json(
                "GET",
                f"/api/2.0/mlflow/registered-models/alias?name={encoded_name}&alias={encoded_alias}",
            )
            mv_obj = res.get("model_version")
            if isinstance(mv_obj, dict):
                return _parse_model_version(mv_obj)
            return None
        except RuntimeError as exc:
            err_text = str(exc)
            if (
                "(404)" in err_text
                or "RESOURCE_DOES_NOT_EXIST" in err_text
                or "not found" in err_text.lower()
            ):
                return None
            raise

    def download_artifact_bytes(
        self,
        artifact_source: str,
        fallback_artifact_path: str = "model.joblib",
    ) -> bytes:
        """Tải nội dung nhị phân của artifact qua MLflow Artifact Proxy."""
        cleaned = artifact_source.strip()
        if cleaned.startswith("mlflow-artifacts:/"):
            rel = cleaned.removeprefix("mlflow-artifacts:/").strip("/")
        elif "://" in cleaned and "/artifacts/" in cleaned:
            rel = cleaned.split("/artifacts/", 1)[1].strip("/")
        else:
            rel = cleaned.strip("/")

        if not rel:
            raise ValueError("Đường dẫn artifact nguồn không được rỗng.")

        if rel == "artifacts" or rel.endswith("/artifacts"):
            rel = f"{rel}/{fallback_artifact_path.lstrip('/')}"

        download_url = f"{self.tracking_uri}/api/2.0/mlflow-artifacts/artifacts/{rel}"
        req = urllib.request.Request(url=download_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return bytes(resp.read())
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Lỗi tải xuống artifact ({exc.code}) từ {download_url}: {error_body}"
            ) from exc
