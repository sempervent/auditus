# AUDITUS operations

## Accelerator contention

`hailo-ollama.service` can occupy the Hailo-10H. Inspect it with:

```bash
systemctl status hailo-ollama.service
```

If it must be stopped, the operator should run:

```bash
sudo systemctl stop hailo-ollama.service
```

Do not uninstall Hailo Ollama. Do not start a second Hailo model while
AUDITUS owns the accelerator.

## Device permissions

```bash
ls -l /dev/hailo0
cat /lib/udev/rules.d/51-hailo-udev.rules
```

On the commissioning host `/dev/hailo0` is `0666`, so a non-root service user
can open it.

## Install commands

These commands require operator authorization. They are not run automatically.
Adapt the service user and paths for the target host.

```bash
sudo mkdir -p /etc/auditus
sudo cp config/auditus.example.toml /etc/auditus/auditus.toml
sudo install -m 0600 /dev/null /etc/auditus/token
# write the token into /etc/auditus/token
sudo cp deploy/systemd/auditus.service /etc/systemd/system/auditus.service
sudo systemctl daemon-reload
sudo systemctl enable --now auditus.service
sudo systemctl status auditus.service
```

Set `security.token_file = "/etc/auditus/token"` in `/etc/auditus/auditus.toml`.
Keep the token file mode `0600`.

Configure Mockingbird with the same token in `stt.api_key_file`.

The committed systemd unit currently matches the installed Gamehendge host
unit, including that host's service user and working directory. Changing
repository source does not restart or redeploy the running service.

## Recovery

Native Hailo `generate_all_text` calls cannot be interrupted safely. If a
request times out, AUDITUS returns HTTP 504 and lets the in-flight accelerator
call finish. systemd `TimeoutStopSec=70` bounds shutdown. If the worker does
not exit, systemd restarts the process according to `Restart=on-failure`.

## Hardware tests

Default pytest excludes hardware tests. Run them only when the accelerator is
available and no production service owns it:

```bash
AUDITUS_HARDWARE_TESTS=1 uv run pytest -m hardware tests/hardware
```
