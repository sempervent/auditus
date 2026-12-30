from auditus.metrics import Metrics


def test_metrics_render_contains_required_names() -> None:
    metrics = Metrics()
    metrics.model_ready.set(1)
    metrics.observe_request("/healthz", 200, 0.01)
    metrics.observe_inference(0.2, 1.0)
    metrics.errors_total.labels(category="timeout").inc()
    payload, content_type = metrics.render()
    text = payload.decode("utf-8")
    assert "text/plain" in content_type
    for name in (
        "auditus_model_ready",
        "auditus_model_load_duration_seconds",
        "auditus_requests_total",
        "auditus_request_duration_seconds",
        "auditus_inference_duration_seconds",
        "auditus_audio_duration_seconds",
        "auditus_real_time_factor",
        "auditus_queue_depth",
        "auditus_errors_total",
    ):
        assert name in text
    assert "fox jumps" not in text
    assert "utterance.wav" not in text
