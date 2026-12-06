.DEFAULT_GOAL := help

PYTHON ?= ai/.venv/bin/python
CONFIG ?= ai/config.toml

.PHONY: help train evaluate test predict weights

help:
	@printf '%s\n' \
		'make train      Huấn luyện ESPCN' \
		'make evaluate   Đo PSNR trên tập validation' \
		'make test       Đo PSNR theo cấu hình [test]' \
		'make predict    Phóng ảnh ×2 và xuất bộ ảnh so sánh' \
		'make weights    In toàn bộ trọng số và bias theo cấu hình [weights]' \
		'make predict CONFIG=ai/lan_02.toml    Dùng cấu hình khác'

train evaluate test predict:
	"$(PYTHON)" -m ai.run "$@" --config "$(CONFIG)"

weights:
	@"$(PYTHON)" -m ai.inspect_weights --config "$(CONFIG)"
