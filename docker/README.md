# 中文嵌入模型服务（Linux + NVIDIA CUDA, Docker）

把中文/多语**嵌入模型**部署成与 Qwen 对话服务（`../../LLM`）平级的**独立、可外部调用**服务：同一官方 llama.cpp CUDA 镜像，换嵌入模型 + `--embeddings` 模式，暴露 OpenAI-compatible `POST /v1/embeddings` 于 `:8081`。合同雷达 `VectorRanker` 与任意 OpenAI 兼容客户端经 HTTP 调它，代码零耦合（只看 `EMBEDDING_BASE_URL`）。

## 为什么单独一个服务

llama.cpp 的 `llama-server` **一个进程只托管一个模型、一种模式**——嵌入要 `--embeddings`，与对话生成互斥，**没法和 Qwen 共用一个进程**。所以嵌入天然是另一个进程、另一个端口，与 Qwen 对称并存。

## 目标环境

```text
Ubuntu 22.04.5 LTS / NVIDIA Driver 535 / CUDA 12.2
2x RTX A4000 16GB
```

策略：**跑在第二张卡 GPU 1**（Qwen 在 GPU 0），两者零争抢。Qwen3-Embedding-0.6B Q8 仅 ~0.8GB，单张 16GB 远远富余。

## 模型选型（二选一，都极小）

| 模型 | 维度 | Q8 显存 | pooling | 说明 |
|---|---|---|---|---|
| **Qwen3-Embedding-0.6B**（默认） | 1024 | ~0.8GB | `last` | 与 Qwen 同族、中文/多语检索 SOTA 级 |
| **bge-m3**（备选） | 1024 | ~0.6–1.2GB | `cls` | 老牌多语强中文、8192 上下文 |

换模型只改 `.env` 的 `EMBED_MODEL_FILE` + `EMBED_POOLING`，调用方不动。要更高召回且显存有富余可上 `Qwen3-Embedding-4B`（2560 维，~4.5GB），代码零改。

## 目录布局（自包含）

```text
~/app/Embedding/
  docker/                       # 本部署套件
    docker-compose.yml
    .env
    test_api.sh
  models/
    Qwen3-Embedding-0.6B/
      Qwen3-Embedding-0.6B-Q8_0.gguf
```

## 步骤

### 1. 宿主机准备（Docker + NVIDIA Container Toolkit）

与 Qwen 套件相同。**同机已为 `../../LLM` 配过则无需重做**；全新机器跑一次 `LLM/docker/setup_docker_gpu.sh` 即可（Docker + nvidia-container-toolkit，两套服务共用）。

### 2. 放模型

```bash
mkdir -p ~/app/Embedding/models/Qwen3-Embedding-0.6B
# 有网：hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf \
#         --local-dir ~/app/Embedding/models/Qwen3-Embedding-0.6B
# 无网：有网机下载后 scp 上传到该目录
ls -lh ~/app/Embedding/models/Qwen3-Embedding-0.6B/
```

### 3. 配置并启动

```bash
cd ~/app/Embedding/docker
cp .env.docker.example .env     # 默认 GPU 1 / 端口 8081 / Qwen3-Embedding-0.6B
docker compose up -d
docker compose logs -f          # 出现 "server listening" 即就绪
```

### 4. 验证

```bash
cd ~/app/Embedding/docker && bash test_api.sh
```

应看到 `/health` OK、`/v1/embeddings` 返回 1024 维向量，以及 `nvidia-smi` 里 GPU 1 占用 ~1GB。

## 合同雷达接入

```bash
# 合同雷达后端 / VectorRanker 侧
EMBEDDING_BASE_URL=http://192.168.16.201:8081/v1
```

调用 `POST /v1/embeddings`，`{"input": "<文本或文本数组>"}` → `{"data":[{"embedding":[...]}]}`。检索查询建议给 query 加指令前缀（Qwen3-Embedding 指令感知，document 不加），实现细节在 VectorRanker。

## 常用运维

```bash
docker compose ps
docker compose logs -f
docker compose restart
docker compose down
docker compose pull && docker compose up -d   # 升级镜像
```

`restart: unless-stopped` 已配，崩溃/重启机器自动拉起。

## 调参对照

| 需求 | 改法（`.env`） |
|---|---|
| 换嵌入模型 | `EMBED_MODEL_FILE=...`（bge-m3 同时把 `EMBED_POOLING=cls`） |
| 换端口 | `EMBED_SERVER_PORT=...`（勿撞 Qwen 的 8080） |
| 换 GPU 卡 | `EMBED_GPU_DEVICE_ID=0`（与 Qwen 共卡也行，0.6B 占用小） |
| 走 CPU | `N_GPU_LAYERS=0`（此规模 CPU 单次查询仍 <100ms） |
| 嵌**长文本**（正文切片、图表描述） | `UBATCH_SIZE`/`CONTEXT_SIZE` ≥ 单条最长 token 数；`BATCH_SIZE` 按"一次塞几条"放大 |
| 只嵌**短摘要**、想省显存 | 三个都回 `2048`（省约 1.5GB），前提是单条不超 2048 token |

### 三个批参数怎么定（别一起放大）

| 参数 | 作用 | 硬约束 | 吃显存 |
|---|---|---|---|
| `-c` `CONTEXT_SIZE` | 单条序列上限 | ≥ 单条最长 token 数 | 中 |
| `-ub` `UBATCH_SIZE` | 单次前向的物理批 | **≥ 单条最长 token 数**（嵌入非因果、整条一次前向） | **重** |
| `-b` `BATCH_SIZE` | 一次请求的总 token 预算 | ≥ 单请求所有条目 token 之和 | 轻 |

实测显存（A4000 16GB，0.6B-Q8）：`-ub 2048` → 2.2GB，`-ub 4096` → 约 4GB，`-ub 8192` → 6.6GB。
所以正确做法是 **`-ub`/`-c` 只给到覆盖最长单条的余量，把吞吐交给 `-b`** —— 而不是三个一起调大。

## 排错

- **`--embeddings` 不识别**：老版 llama.cpp 用 `--embedding`（单数）。本镜像新版用 `--embeddings`；若日志报未知参数，改 compose 里该项。
- **`could not select device driver "nvidia"`**：nvidia-container-toolkit 没装好，见 `LLM/docker/setup_docker_gpu.sh`。
- **端口被占**：8081 若被占改 `EMBED_SERVER_PORT`；确认与 Qwen 8080 不撞。
- **向量维度不对/全 0**：确认 `EMBED_POOLING` 与模型匹配（Qwen3-Embedding=last、bge=cls）。

### 内存占用异常高（容器吃满 ~8GB RAM）

**现象**：`docker stats` 看 `Qwen3-Embedding-0.6B` 内存 9GB+，但模型只有 0.6B，远超预期（应 <1GB）。

**定位**：进容器看 `/proc/1/smaps`，发现 `[heap]` 占 8GB+；再翻 `docker logs`：

```
I srv  load_model: prompt cache is enabled, size limit: 8192 MiB
I srv update: cache state: 677 prompts, 8186.165 MiB (limits: 8192.000 MiB)
```

**根因**：llama.cpp 9765（[PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391)）默认开 **8GB prompt cache**。对 embedding 服务是纯浪费——每次输入几乎都是唯一文本（合同摘要/查询），**命中率近 0**，却把 8GB RAM 占满后才触发 LRU 淘汰。

**修复**（已固化在 compose）：`command` 加 `--cache-ram 0` 关闭 prompt cache。日志确认生效：

```
W srv init: --cache-idle-slots requires --cache-ram, disabling
```

> 经验：embedding / rerank 这种**无状态、输入高度离散**的服务一律禁用 prompt cache；只有对话补全那种**会话复用前缀**的场景才有价值。

### `-ub` / `-c` 偏大虚占显存

`-ub` / `-c` 直接决定计算缓冲显存：0.6B 配 8192 会让 GPU 多吃 ~4GB。若调用方只嵌短摘要（远不到 2048 token），把三个都设回 `2048` 可省约 1.5GB —— 但**先确认单条最长 token 数**，定小了不是变慢而是服务崩，见下条。

### 批参数定太小 → 服务被打崩（调用方看到 HTTP 500）

**现象**：调用方批量嵌入时收到 `HTTP 500 Internal Server Error`，重试仍失败；服务端看着"自己重启了一下"，几秒后 `/health` 又恢复 200。单条小请求一直正常，所以很容易误判成"调用方的问题"。

**根因**：单次请求的总 token 数超过 `-b`（或单条超过 `-ub`/`-c`）时，llama.cpp 直接 abort 退出，容器 `restart: unless-stopped` 把它拉起来。**不是 OOM，也不是超时。**

**定位**（从小到大压，崩的那一档就是边界）：

```bash
python3 -c "
import json,urllib.request,time
for n in (1,2,4,8,16,32):
    body=json.dumps({'input':['政'*2000]*n}).encode()
    req=urllib.request.Request('http://127.0.0.1:8081/v1/embeddings',body,{'content-type':'application/json'})
    t=time.time()
    try:
        with urllib.request.urlopen(req,timeout=180) as r: d=json.loads(r.read())
        print(f'{n} 条 x 2000 字符  OK  {time.time()-t:.1f}s')
    except Exception as e: print(f'{n} 条 x 2000 字符  崩  {type(e).__name__}')
"
```

**2026-07-30 实测**（调整前 `-c/-b/-ub` 全 2048）：1 条 OK、2 条 OK、**4 条即崩**。起因是新接入的 KOS 政策知识库嵌的是正文切片（含 VLM 生成的图表描述），最长单条 1937 字符（中文约 1400–1900 token），而调用方按 32 条一批发送。

**处置**：`-ub`/`-c` 提到覆盖最长单条的余量（4096），`-b` 按"一次塞几条"放大（16384）。调用方侧也可以把批量调小，但那治标 —— 两条超长切片照样能超 `-b`；根治是按**总 token 数**而非条数切批。
