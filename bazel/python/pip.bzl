"""Arguments for the requirements update command; modules own pip repositories."""

PIP_EXTRA_ARGS = [
    "--cache-dir=~/.cache/pip",
    "--index-url=https://mirrors.aliyun.com/pypi/simple/",
    "--verbose",
]
