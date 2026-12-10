"""``python -m abk.mcp [transport]`` 入口：把 MCP server 跑在 stdio 上（客户端拉起本进程即可用）。

启动依赖与各轨动态库路径（GPU 的 ``NV``/``CUDA_PATH``、MPI 拉起侧 ``LD_LIBRARY_PATH``/``OPAL_PREFIX``）
写在 :mod:`abk.mcp.server` 模块 docstring（单一来源，禁另开文档）。这里不做任何路径探测——环境属于
部署方，脚本里猜路径比报错更难查。
"""

from __future__ import annotations

import sys

from .server import main

if __name__ == "__main__":
    main("stdio" if len(sys.argv) < 2 else str(sys.argv[1]))
