# -*- coding: utf-8 -*-
"""sra-bench 端到端评测框架。

五种方法：direct / oracle / llm_selection / progressive_disclosure / calibration
阶段：freeze-split → build-retrieval → run → judge → report
入口：python -m e2e_eval.pipeline <subcommand> --config e2e_config.yaml
"""

__version__ = "0.1.0"
