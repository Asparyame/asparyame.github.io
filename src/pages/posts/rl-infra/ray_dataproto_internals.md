---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: veRL Single Controller + Ray 底层数据传输全链路解析
description: 拆解 veRL 中 DataProto 经由 Ray CoreWorker、Plasma 共享内存、gRPC 与 Ownership 模型的全链路数据流转。
date: 2026-12-10
---

> 本文详细拆解 `verl` 中 `wg.run_step(data)`（`Dispatch.DP_COMPUTE_PROTO`）在操作系统、共享内存、gRPC 和 Ray 分布式对象存储层面到底发生了什么：
> **切分 → 序列化写入 Ray 共享内存（Plasma Object Store）→ 通知 Worker 取数 → Worker 写回 → Driver 取回拼接与内存回收**。

---

## 0. 全景时序图

```mermaid
sequenceDiagram
    participant D as "Driver (CoreWorker)"
    participant P1 as "Node A Plasma Store (/dev/shm)"
    participant R1 as "Node A Raylet (ObjectManager)"
    participant R2 as "Node B Raylet (ObjectManager)"
    participant P2 as "Node B Plasma Store (/dev/shm)"
    participant W as "Worker Actor (CoreWorker)"

    Note over D: "1. DataProto.chunk(N) 逻辑切分"
    Note over D: "2. 序列化 (Pickle 5 + Out-of-Band Buffer)"
    D->>P1: "Unix Socket: Create(ObjID_in, 64MB) + mmap写入 + Seal"
    D->>W: "gRPC PushTask(method, arg=ObjID_in, return=ObjID_out, owner=Driver)"

    alt "同机 (Worker 也在 Node A)"
        W->>P1: "Unix Socket: Get(ObjID_in) -> 返回 fd + offset, mmap 零拷贝映射"
    else "跨机 (Worker 在 Node B)"
        W->>R2: "请求 ObjID_in (本机缺失)"
        R2->>D: "向 Owner 查位置 -> 在 Node A"
        R2->>R1: "gRPC ObjectPull (分块 TCP 拉取 64MB)"
        R1->>P1: "读取 64MB"
        R2->>P2: "写入 Node B Plasma Store"
        W->>P2: "Unix Socket: Get(ObjID_in) -> mmap 映射"
    end

    Note over W: "3. 反序列化 + 执行 run_step()"
    W->>P2: "Unix Socket: Create(ObjID_out, 64MB) + 写入 + Seal"
    W-->>D: "gRPC PushTaskReply(ObjID_out 已在 Node B 就绪)"
    Note over D: "4. ray.get() 触发取回 (同机 mmap / 跨机 Pull 回 P1)"
    Note over D: "5. 反序列化 + DataProto.concat (torch.cat 重新拷贝拼接)"
```

---

## 1. 切分（`verl` Driver 进程内部）

在 `verl/single_controller/ray/base.py` 的 `func_generator` 中，Driver 调用 `wg.run_step(data)` 后：

1. **执行 `dispatch_fn`**：对于 `Dispatch.DP_COMPUTE_PROTO`，调用 `DataProto.chunk(world_size)`。
   - **`batch`（`TensorDict`）**：底层调用 `torch.chunk()`，在 Driver 内存中**只创建张量视图（View）**，几乎不发生数据拷贝。
   - **`non_tensor_batch`（`dict[str, np.ndarray(dtype=object)]`）**：对 NumPy 对象数组做切片，同样是浅引用。
2. **下发异步调用**：`execute_all_async` 遍历 `self._workers`，依次调用 `worker.run_step.remote(chunk_i)`。
3. 从 `.remote(...)` 这一行开始，控制权从 Python 层的 `verl` 进入 Ray 的 C++ 核心组件 **`CoreWorker`**。

---

## 2. 序列化并写入共享内存（100 KB 分水岭）

Ray 的 `CoreWorker` 拿到参数 `chunk_i` 后，使用 **CloudPickle / Pickle 5（Out-of-Band Buffer 协议）** 进行序列化，把对象拆成两部分：
- **Metadata + Python 对象字节流**：`DataProto` 外壳、字典、`non_tensor_batch` 里的字符串/列表等；
- **大块原始字节缓冲区（Buffers）**：`Tensor` / `NumPy` 的连续底层内存（避免先把 Tensor 拷贝进 Python `bytes` 对象再 pickle）。

序列化完成后，Ray 根据对象总大小按 **`max_direct_call_object_size`（默认 100 KB）** 走两条完全不同的路径：

### 路径 1：≤ 100 KB（Inline 内联路径）
- **完全不经过 Plasma Object Store**。
- 直接把序列化后的字节内联塞进下一步发给 Worker 的 gRPC 请求体里，随控制面 RPC 一次性发给对方内存。

### 路径 2：> 100 KB（Plasma 共享内存路径）
以 64 MB 的 `chunk_i` 为例：
1. **生成 `ObjectID` 并登记 Ownership**：Driver 的 `CoreWorker` 为该对象生成全局唯一的 `ObjectID_in`，并在自己本地维护的 **Ownership Table** 中记录：“我是 Owner，该对象当前位于本机（Node A）Plasma”。
2. **向 Plasma 申请共享内存**：Driver 通过本地 **Unix Domain Socket**（Windows 下为本地 Socket/命名管道）向本机守护进程 **Plasma Store** 发 `Create(ObjectID_in, size)`。
3. **分配 `/dev/shm` 与 `mmap` 映射**：Plasma Store 在 Linux 的 `/dev/shm`（`tmpfs` 内存文件系统）中分配一块 64 MB 共享内存，并将**文件描述符（fd）与偏移量（offset）**传回给 Driver。
4. **写入并封存（Seal）**：Driver 通过 `mmap` 将该块物理内存映射到自身虚拟地址空间，将 metadata 与 Tensor buffers 写入（`memcpy`），完成后调用 **`Seal`**。
   - 一旦 `Seal`，对象在 Plasma 中**严格只读不可变（Immutable）**，彻底消除多进程并发读写竞争。

> **为什么 `non_tensor_batch` 臃肿会严重拖慢系统？**
> 规整 Tensor 走 Pickle 5 Out-of-Band Buffer 可以整块 `memcpy`；而 `non_tensor_batch` 中的嵌套 Python 对象必须由 Driver 单核 CPU 递归跑 Python `pickle` 编码/解码，CPU 开销极高。

---

## 3. 如何通知 Worker 来取数值？（控制面与数据面解耦）

**关键机制：Ray 调用 Actor 方法不经中心调度器（GCS），而是点对点直连（Direct Actor Call）。**

### 3.1 控制面通知：gRPC `PushTask`
- 创建 Actor 时，Driver 已从 GCS 获取每个 Worker Actor 的直连地址（`IP:Port`）并缓存在 `ActorHandle` 中。
- Driver 的 `CoreWorker` 直接通过 **gRPC** 向目标 Worker 的 `CoreWorker` 发送 **`PushTask` RPC**。
- 这个 RPC 包体很小，只携带：
  - 方法名（`run_step`）与调用序号（保证同一 Actor 顺序执行）；
  - 参数引用：**`ObjectID_in` + Owner 地址（Driver 的 `IP:Port`）**；
  - 预分配的返回值占位符：**`ObjectID_out` + Owner 地址（Driver 的 `IP:Port`）**。

### 3.2 数据面取数：同机 `mmap` vs 跨机 Object Pull
Worker 收到 `PushTask` 后，发现参数是 `ObjectID_in`（非 Inline），根据所在节点走两条路：

- **情况 A：同机（Driver 与 Worker 在同一台宿主机）**
  1. Worker 通过本地 Unix Domain Socket 向本机 Plasma Store 发 `Get(ObjectID_in)`；
  2. Plasma 查到对象已 `Seal` 且就在本机 `/dev/shm`，返回对应的 **fd + offset**；
  3. Worker 调用 `mmap` 将**同一批物理内存页**映射到自己的虚拟地址空间——跨进程传输本身是 **0 拷贝**；
  4. **反序列化细节**：NumPy 数组可直接包裹共享内存指针做到只读零拷贝；但 **PyTorch Tensor 通常需要可写或独立 Storage，反序列化时往往会触发一次 `memcpy` 拷贝到 Worker 私有堆内存**。

- **情况 B：跨机（Driver 在 Node A，Worker 在 Node B）**
  1. Worker 问 Node B 的 Raylet 要 `ObjectID_in`，本机 Plasma 未命中；
  2. Node B 的 Raylet（内的 **Object Manager**）通过 `PushTask` 里的 **Owner 地址**联系 Driver 查询位置（Object Directory），得知副本在 Node A；
  3. Node B 的 Object Manager 向 Node A 的 Object Manager 发起 **gRPC Object Pull**，通过 TCP/集群网络分块拉取 64 MB；
  4. 拉取完成后写入 Node B 的 Plasma Store 并 `Seal`，唤醒等待的 Worker 线程，再按情况 A 进行 `mmap` 映射和反序列化。

---

## 4. Worker 算完如何返回数据？（Ownership 模型）

Ray 采用去中心化的 **Ownership 模型**：**谁发起 `.remote()` 调用，谁就是该返回值 `ObjectRef` 的 Owner**（此处是 Driver）。

Worker 执行完 `run_step(chunk_i)` 得到 64 MB 返回值 `out_chunk` 后，同样按 **100 KB 阈值**处理：

1. **≤ 100 KB（小返回值，如标量、状态 dict、指标）**：
   - Worker 直接将序列化字节 **Inline 塞入 gRPC `PushTaskReply`**，一步返回给 Driver 的 `CoreWorker` 内存（完全不碰 Plasma，所以实验 0B 中同进程交接的空 RPC 仅 ~1.8 ms）。
2. **> 100 KB（大返回值，如 64 MB `DataProto`）**：
   - Worker 使用 `PushTask` 预先分配好的 **`ObjectID_out`**，通过本地 Unix Domain Socket 将 `out_chunk` 序列化写入 **Worker 所在节点的 Plasma Store** 并 `Seal`；
   - **注意（跨机惰性拉取）**：Worker 不会主动把 64 MB 推回 Driver，而是在 gRPC `PushTaskReply` 里仅返回轻量的元数据通知（`in_plasma = true, size = 64MB, location = Node_B`）；
   - Driver 收到 `PushTaskReply` 后，在本地 **Ownership Table** 中标记 `ObjectID_out` 已就绪并记录其所在节点。

> **惰性拉取的意义**：若下一步不是由 Driver `ray.get()`，而是直接把 `ObjectRef` 传给下游另一个 Worker，则下游 Worker 会直接从 Node B 拉取数据，完全绕过 Driver！但在 `verl` 的同步 `DP_COMPUTE_PROTO` 中，Driver 会立刻 `ray.get()` 做 `concat`，因此数据最终仍汇流回 Driver。

---

## 5. Driver 取回、拼接与内存回收

回到 `verl/single_controller/ray/base.py`：
```python
if blocking:
    output = ray.get(output)      # output 为 N 个 ObjectRef
output = collect_fn(self, output) # 调用 DataProto.concat(output)
```

1. **`ray.get([ref0, ..., ref_{N-1}])`**：
   - Driver 阻塞等待所有 `ObjectRef` 就绪；
   - **同机**：直接向本机 Plasma Store `Get` 并 `mmap` 读出、反序列化为 N 份 `DataProto`；
   - **跨机**：Driver 所在节点的 Raylet 并发向各 Worker 节点发起 **Object Pull**，经网络将全部结果拉回 Driver 节点的 Plasma Store 后再反序列化（**多机场景下 Driver 网卡与内存容易成为单点瓶颈**）。
2. **`DataProto.concat(output)`**：
   - 对 `TensorDict` 中每个 key 调用 `torch.cat(..., dim=0)`，在 Driver 堆内存中**重新分配一整块连续内存（256 MB）**并把 N 份拷贝拼接。
3. **分布式引用计数回收（GC）**：
   - 当所有持有 `ObjectRef` 的 Python 引用都被释放（引用计数归零）时，Owner（Driver 的 `CoreWorker`）会异步通知持有副本的各节点 Raylet，释放或驱逐 Plasma Store 中对应的 `/dev/shm` 内存块。

---

## 6. 复盘：为什么阶段 0A 中 256 MB 往返耗时 > 1 秒？

以阶段 0A（`exp0a_dataproto_wall.py`）同机 4 Workers 传递 256 MB `DataProto` 实测 `E2E ≈ 1068 ms`（有效往返带宽 ~480 MB/s）为例，数一下真实发生的内存搬运次数：

1. Driver 私有内存 → **序列化并写入 Plasma Store**（256 MB）
2. 4 个 Worker 读出 Plasma → **反序列化成可写 PyTorch Tensor**（256 MB）
3. 4 个 Worker 算完 → **序列化并写入 Plasma Store**（256 MB）
4. Driver `ray.get()` 读出 Plasma → **反序列化为 4 份 Tensor**（256 MB）
5. Driver `DataProto.concat` → **`torch.cat` 重新拼成连续大 Tensor**（256 MB）

哪怕同机不走网卡，一次往返也要把 **256 MB 搬运 4~5 遍（> 1 GB 内存读写 + 序列化开销）**；跨机还要叠加上 TCP 带宽墙。

---

## 7. RL Infra 实战与面试速记要点

1. **为什么租容器跑 `verl` 必须检查 `df -h /dev/shm`？**
   - Plasma Object Store 默认挂载在 `/dev/shm`（通常占容器内存上限的 30%）。如果 Docker 容器给 `/dev/shm` 默认只有 64 MB，大 `DataProto` 写入会触发磁盘 spill 甚至直接 `Bus error` 崩溃。
2. **什么时候数据不会进 Plasma？**
   - 小于 100 KB 的参数/返回值直接走 gRPC Inline；超过 100 KB 才走 Plasma。
3. **为什么 `verl` 绝不用 `DataProto` 传模型权重？**
   - 7B BF16 模型约 14 GB，走 Driver + Plasma 往返一次需要数十秒且直接打爆 Driver 内存与网卡；因此权重同步必须走 `checkpoint_engine`（GPU 间 NCCL Broadcast / CUDA IPC / RDMA）。
4. **如何优化 `DataProto` 控制面开销？**
   - 尽早 `pop` 掉不需要跨阶段传递的字段（尤其是大文本 `non_tensor_batch`）；
   - 在多阶段流水线中尽量传递 `DataProtoFuture`（延迟 `ray.get()`），让 Ray 的惰性拉取机制减少回流 Driver 的不必要搬运。
