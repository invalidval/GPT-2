# GPT-2 Pretrain Lab · 轻量实验看板

专为云存储卷 + 局域网展示设计的预训练实验记录与实时监控网页。

## 设计特点

- **零第三方依赖**：纯 Python 3 标准库后端 + 纯原生 HTML/CSS/JS 前端，**不需要 Node、npm、Flask、TensorBoard 或任何外部 CDN**。直接放在个人云存储卷（如 `/workspace/chenyu/code/handmake/dashboard/`）即可运行，容器重建也不受影响。
- **直接读取 TensorBoard 事件文件**：内置纯 Python TFRecord/Protobuf 解析器（`tfevents_reader.py`），直接读取 `ckpts/**/events.out.tfevents.*`，避开容器系统 `tensorboard` 插件冲突与代理拦截 gRPC 的问题；同时兼容解析训练 `*.log` 中的 `step | loss | lr` 与 `val loss`。
- **数据全部落盘在云存储卷**：实验记录、说明、启动命令、评测分数持久化在同目录的 `experiments.json`（原子写入防损坏），既可在网页端增删改，也可直接用编辑器修改或随 Git 同步。
- **自动联动项目真实文件**：自动扫描 `gpt2/configs/*.json`、`data/*/meta.json`、`ckpts/**/checkpoint_*.pt`、`*.log` 与 `nvidia-smi`。

## 放在云存储卷上如何启动

### 1. 同步到云存储卷

把本地 `dashboard/` 目录同步到云存储卷的项目目录 `/workspace/chenyu/code/handmake/dashboard/`（或任意 `/workspace/chenyu/...` 路径，只需相应调整 `config.json` 中的相对/绝对路径）。

```bash
rsync -avP ~/Documents/code/gpt-2-my/dashboard/ 3d_run:/workspace/chenyu/code/handmake/dashboard/
```

### 2. 在云端后台常驻启动（推荐用 tmux）

```bash
# 新建名为 web 的 tmux 会话（断开 SSH 后网页继续运行）
tmux new -s web

# 启动看板（默认监听 0.0.0.0:8080）
bash /workspace/chenyu/code/handmake/dashboard/start.sh
```

> 离开 tmux 保持后台运行：先按 `Ctrl+B`，松开后再按 `D`。  
> 之后重新查看：`tmux attach -t web`。

如需更换端口或指定自定义路径（无需改代码）：

```bash
bash /workspace/chenyu/code/handmake/dashboard/start.sh --port 8088 --ckpt-dir /workspace/chenyu/code/ckpts
```

### 3. 局域网 / 本机访问

启动后终端会打印本机与局域网 IP 地址，例如 `http://10.178.100.161:8080`：
- **局域网内同事**：若服务器内网端口直通，直接浏览器打开 `http://<服务器IP>:8080`。
- **如果容器端口需要 SSH 转发**：在自己电脑执行一次转发，然后打开 `http://127.0.0.1:8080`：
  ```bash
  ssh -L 8080:127.0.0.1:8080 3d_run
  ```

## 目录结构

```
dashboard/
├── config.json          # 端口、刷新间隔、各目录扫描路径（相对或绝对路径均可）
├── experiments.json     # 实验记录持久化文件（网页编辑后自动写入这里）
├── server.py            # 零依赖多线程 HTTP 服务端 + REST API
├── data_scanner.py      # 扫描 configs / meta.json / ckpts / logs / GPU
├── tfevents_reader.py   # 纯标准库 TensorBoard tfevents 标量读取器
├── start.sh             # 一键启动脚本
└── static/
    ├── index.html
    ├── style.css
    └── app.js
```
