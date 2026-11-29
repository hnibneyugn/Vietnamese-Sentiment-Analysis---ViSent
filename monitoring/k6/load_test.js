import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  stages: [
    { duration: "10s", target: 5 },
    { duration: "25s", target: 10 },
    { duration: "10s", target: 0 },
  ],
  thresholds: {
    http_req_duration: ["p(95)<1500"],
  },
};

const BASE_URL = __ENV.API_URL || "http://visent-api:8000";

const SAMPLES = [
  "Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh, rất hài lòng!",
  "Chất lượng tuyệt vời so với tầm giá, sẽ tiếp tục ủng hộ shop.",
  "Hàng lỗi không dùng được, chất lượng quá kém và thất vọng.",
  "Đóng gói sơ sài làm móp méo hết hộp, phí tiền thực sự.",
  "Sản phẩm dùng tạm ổn, phù hợp với mức giá bình dân.",
  "Mọi thứ ở mức bình thường, đủ dùng hàng ngày.",
];

export default function () {
  const sample = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
  const reqId = `k6-${__VU}-${__ITER}-${Date.now()}`;

  const res = http.post(
    `${BASE_URL}/predict`,
    JSON.stringify({ text: sample }),
    {
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": reqId,
      },
    }
  );

  check(res, {
    "status is 200": (r) => r.status === 200,
    "has X-Request-ID": (r) => Boolean(r.headers["X-Request-Id"] || r.headers["X-Request-ID"]),
  });

  if (__ITER === 0) {
    console.log(`[k6] Sample X-Request-ID=${reqId} | status=${res.status}`);
  }

  sleep(0.2);
}

