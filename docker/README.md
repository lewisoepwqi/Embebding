# 中文嵌入模型服务（Linux + NVIDIA CUDA, Docker）

把中文/多语**嵌入模型**部署成与 Qwen 对话服务（`../../LLM`）平级的**独立、可外部调用**服务：同一官方 llama.cpp CUDA 镜像，换嵌入模型 + `--embeddings` 模式，暴露 OpenAI-compatible `POST /v1/embeddings` 于 `:8081`。合同雷达 `VectorRanker` 与任意 OpenAI 兼容客户端经 HTTP 调它，代码零耦合（只看 `EMBEDDING_BASE_URL`）。

## 为什么单独一个服务

llama.cpp 的 `llama-server` **一个进程只托管一个模型、一种模式**——嵌入要 `--embeddings`，与对话生成互斥，**没法和 Qwen 共用一个进程**。所以嵌入天然是另一个进程、另一个端口，与 Qwen 对称并存。

## 目标环境

```text
Ubuntu 22.04.5 LTS / NVIDIA Driver 535 / CUDA 12.2
2x RTX A4000 16GB
```

策略：默认跑在 **GPU 0**（与 Qwen3.5-9B 共卡）。GPU 1 已被 PaddleOCR 与 Rerank-VL 占满，
0.6B 嵌入放 GPU 0 更合理（共卡仍有富余，见下「整机 GPU 分配」）。Qwen3-Embedding-0.6B Q8 生产配置下整机占用约 3.8GB，单张 16GB 富余。

> 历史：本服务最初用 GPU 1 与 Qwen 零争抢；2026-07-30 GPU 1 显存腾挪（PaddleOCR + Rerank-VL 入驻）后改到 GPU 0。

## 整机 GPU 分配（2× RTX A4000 16GB，2026-07-30 腾挪后实测）

| GPU | 服务 | 实测占用 |
|---|---|---|
| 0 | Qwen3.5-9B（llama.cpp，镜像已钉 tag） | 8,132 MiB |
| 0 | bge-reranker-v2-m3（llama.cpp） | 514 MiB |
| 0 | **Qwen3-Embedding-0.6B（本服务，-c 16384 / -ub 2048）** | **约 3,838 MiB** |
| 1 | PaddleOCR（OCR 服务） | 空闲 382 / **生产峰值 6,926** |
| 1 | Rerank-VL（vLLM，Qwen3-VL-Reranker-2B） | 池子约 7,860（util 0.48） |

GPU 0 合计约 12.5GB / 16GB；GPU 1 合计约 9.7GB / 16GB。共卡的关键纪律：**先确认同卡服务的生产峰值再分配**（OCR 轻量接口 650MiB 与生产 `/ingest` 6,926MiB 差 25 倍，详见 `~/app/OCR`）。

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
cp .env.docker.example .env     # 默认 GPU 0 / 端口 8081 / Qwen3-Embedding-0.6B
docker compose up -d
docker compose logs -f          # 出现 "server listening" 即就绪
```

### 4. 验证

```bash
cd ~/app/Embedding/docker && bash test_api.sh
```

应看到 `/health` OK、`/v1/embeddings` 返回 1024 维向量，以及 `nvidia-smi` 里 GPU 0 本服务占用约 3.8GB（`-c 16384` 时；若 `-c` 更小则更低）。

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
| 嵌**长文本**（正文切片、图表描述） | 放大 `CONTEXT_SIZE`（便宜）；`UBATCH_SIZE` 只需 ≥ 单条最长 token 数 |
| 只嵌**短摘要**、想省显存 | 三个都回 `2048`（省约 1.5GB，省的是 `-ub`），前提是**整批**不超 2048 token |

### 三个批参数怎么定（别一起放大）

| 参数 | 作用 | 硬约束 | 吃显存 |
|---|---|---|---|
| `-c` `CONTEXT_SIZE` | **整批所有条目的 token 总和上限** | ≥ 单请求全部条目 token 之和 | **轻**(0.6B 的 KV cache 很小) |
| `-ub` `UBATCH_SIZE` | 单次前向的物理批 | **≥ 单条最长 token 数**（嵌入非因果、整条一次前向） | **重**(计算缓冲) |
| `-b` `BATCH_SIZE` | 逻辑批 | 对嵌入请求几乎不构成约束，与 `-c` 对齐即可 | 轻 |

实测显存（A4000 16GB，0.6B-Q8）：`-ub 2048` → 2.2GB，`-ub 4096` → 约 4GB，`-ub 8192` → 6.6GB（`-ub` 单项开销）；
`-c` 小幅上调（2048→4096）显存几乎没涨，但**生产用的大 `-c`** 会按 `n_parallel` 放大 KV cache ——
本服务 `-c 16384` / `-ub 2048` / `n_parallel=4` 整机实测约 **3,838 MiB**（比 `-c 4096` 时多了约 1.4GB）。

所以正确做法是 **放大 `-c` 换容量（相对便宜），`-ub` 只给到覆盖最长单条的余量（贵）** ——
不是三个一起调大，也不是靠 `-b`。`-c` 调很大时记得按 `n_parallel` 估算 KV cache 增量。

**换算参考**：中文正文约 1 token/字符，`-c 16384` ≈ 一次请求最多约 1.6 万字符。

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

### `-ub` 偏大虚占显存

`-ub` 决定计算缓冲显存：0.6B 配 8192 会让 GPU 多吃 ~4GB，而它**只需要装下最长的那一条**。
`-c` 则相反——0.6B 的 KV cache 很小，放大它几乎不花显存，却直接决定「一次能塞多少内容」。
若调用方只嵌短摘要，把三个都设回 `2048` 可省约 1.5GB —— 但**先确认整批 token 之和**，
定小了不是变慢而是服务崩，见下条。

### 批参数定太小 → 服务被打崩（调用方看到 HTTP 500）

**现象**：调用方批量嵌入时收到 `HTTP 500 Internal Server Error`，重试仍失败；服务端看着"自己重启了一下"，几秒后 `/health` 又恢复 200。单条小请求一直正常，所以很容易误判成"调用方的问题"。

**根因**：单次请求**所有条目的 token 之和**超过 `-c` 时，服务返回
`{"error":{"message":"Context size has been exceeded."}}`；更极端时直接 abort 退出、
由 `restart: unless-stopped` 拉起（表现为连接被重置）。**不是 OOM，也不是超时，也不是 `-b`。**

> ⚠ **别用重复字符压测**。`'政'*2000` 这种会被 BPE 高度合并，token 数远小于字符数，
> 测出来的边界是假的（本次排查就被它误导过一轮）。**必须用真实语料。**

**定位**（从小到大压，崩的那一档就是边界）：

```bash
# texts.json = 一个真实语料的 JSON 数组（从你的库里导最长的若干条），最长优先 = 最坏情况
python3 -c "
import json,urllib.request,urllib.error,time
chunks=json.load(open('texts.json'))
for n in (1,2,3,4,6,8,12,16):
    batch=chunks[:n]; tot=sum(len(x) for x in batch)
    body=json.dumps({'input':batch}).encode()
    req=urllib.request.Request('http://127.0.0.1:8081/v1/embeddings',body,{'content-type':'application/json'})
    t=time.time()
    try:
        with urllib.request.urlopen(req,timeout=180) as r: d=json.loads(r.read())
        print(f'{n:2d} 条 / {tot:6d} 字符  OK  {time.time()-t:.2f}s')
    except urllib.error.HTTPError as e:
        print(f'{n:2d} 条 / {tot:6d} 字符  HTTP {e.code}  {e.read().decode()[:120]}'); break
    except Exception as e:
        print(f'{n:2d} 条 / {tot:6d} 字符  {type(e).__name__}'); break
"
```

**2026-07-30 实测**（真实政策切片，最长优先）：

| `-c` | 结果 |
|---|---|
| 2048 | 1 条 OK、2 条 OK、**4 条 ×2000 字符即崩** |
| 4096 | 3 条 / 5745 字符 OK、**4 条 / 7445 字符 崩**（`Context size has been exceeded`） |
| 16384 | **20 条 / 11,200 字符 OK**（实测返回 20×1024 维，容器未重启） |

起因是新接入的 KOS 政策知识库嵌的是正文切片（含 VLM 生成的图表描述），最长单条 1937 字符
（中文约 1 token/字符），而调用方按 32 条一批发送 —— 整批 token 之和远超 `-c`。

**处置**：放大 `-c`（16384 ≈ 一次 1.6 万字符，盖住调用方 `EMBED_MAX_BATCH_CHARS=12000` 的批 + 余量），
`-ub` 降到 2048（覆盖上面记录的最长单条 1937 字符 ≈ 1400–1900 token，余量约 1.1 倍，够装最长单条即可）。
**调用方也必须配合**：按**总字符/token 数**切批，而不是按条数 —— 否则几条超长文本照样撑爆 `-c`，
把批量数字调小只是治标。

> ⚠️ 2026-07-30 还踩了一刀：有人按「单条最长分片」去定 `-c`、把它降到 4096，但 `-c` 是
> **整批 token 之和**上限——调用方 12,000 字符的批要 7,200–12,000 token，4096 装不下，
> 正常批量请求会直接失败。当天发现后已回滚到 16384。**改 `-c` 前务必先查调用方的批预算**，
> 别拿单条长度当依据。
>
> 同理，**别拿「已成功嵌入的最长分片」当 `-ub` 的依据**——那是幸存者偏差：更长的分片可能
> 因别的原因还没嵌上，不代表它们不存在。要按**切分策略允许的最长**来定。
