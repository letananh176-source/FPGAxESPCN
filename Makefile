.DEFAULT_GOAL := help

PYTHON ?= ai/.venv/bin/python
CONFIG ?= ai/config.toml
CONFIG_ARG = $(if $(CONFIG),--config "$(CONFIG)")

.PHONY: help train evaluate test predict weights quantize

help:
	@printf '%s\n' \
		'make train      Huấn luyện ESPCN' \
		'make evaluate   Đo PSNR và LPIPS trên tập validation' \
		'make test       Đo PSNR và LPIPS theo cấu hình [test]' \
		'make predict    Phóng ảnh ×2 và xuất bộ ảnh so sánh' \
		'make weights    In toàn bộ trọng số và bias theo cấu hình [weights]' \
		'make quantize   Xuất trọng số INT8 theo cấu hình [quantize]' \
		'Cấu hình mặc định: ai/config.toml' \
		'make predict CONFIG=ai/lan_02.toml    Dùng cấu hình đã lưu'

train evaluate test predict quantize:
	"$(PYTHON)" -m ai.run "$@" $(CONFIG_ARG)

weights:
	@"$(PYTHON)" -m ai.scripts.inspect_weights $(CONFIG_ARG)
