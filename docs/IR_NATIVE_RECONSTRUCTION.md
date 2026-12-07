# 红外导引头与飞机红外签名：原生重建补充

本文说明 `src/aim120_model/reconstructed/infrared.py` 与 `aircraft_infrared.py` 新增的机制。地址以仓库一贯使用的 **2.59.0.86**（`.86`）为准，并在 **2.62.0.20 dev**（exe sha1 `11b519d0bb8e218a58f1290c86b10e10e26943f0`）上逐项对照过，常数与控制流一致。正式服 **2.61.0.64** 的 exe 中相关键名都存在，但未逐条重新核对。没有回放标定，也没有进游戏实测。

## 1. 波段编号

| 位 / 波段 | 来源 | gameplay.blk 字段 |
|---|---|---|
| 0 | 发动机 | `engineInfraRedBrightnessSourcesMask=1` |
| 1 | 机体 | `airframeInfraRedBrightnessSourcesMask=2` |
| 2 | 热诱弹（`emission2`）、太阳、火箭发动机 | `sunInfraRedBrightnessSourcesMask=4`、`rocketEngineInfraRedBrightnessSourcesMask=4` |
| 7 | 加力 | `engineAfterburnerInfraRedBrightnessSourcesMask=128` |
| 3、4、6、8 | 红外干扰机 | `targetSignature.Optic.InfraRed.ircmSourceMask` = 8/16/64/256 |

`opticalSeeker.rangeBandN` 是这些波段的灵敏度距离。`radarSeeker` 块里的 `band:i=N` 是雷达频段编号，两者无关。

## 2. 导引头（`InfraredSeeker`）

| 机制 | .86 | dev 2.62.0.20 | 实现 |
|---|---|---|---|
| 波段跳过 | `143FF2ABC`/`143FF2B04` | 选择器 `0x3D0D670` | 灵敏度 `max(1,R²)/C0 < 5e-5`（R 约小于 1.1 m）的波段不参与取最大值。rangeBand 为 0 的波段完全不可见 |
| 多目标分辨开关 | `143FEEBF0` | `0x3D09B30` | `targetsResolution` 只影响门外物体，门内物体照旧加总 |
| 门外分团 | `143FEEC6A`..`143FEECE0` | `0x3D09B9C`..`0x3D09C38` | 两轴都满足 `|Δ| − 0.5·(sᵢ+sⱼ) < sin(gateWidth/2)` 时并入找到的第一个团，s 为角尺寸（尺寸/距离） |
| 最近团 | `143FEFACE` | `0x3D0A932` | 团的信号加权平均方向投影到门坐标后，`u²+v²` 最小的团成为门外集合，初值 2.1e9 等于无距离限制 |
| 太阳强度 | `143FF0AC3`..`143FF0D58` | `0x3D0B3A5`..`0x3D0B580` | `S = sunMult · max_k max(1,R_k²) · g(θ)`，与距离无关。θ 减去 0.5° 后：在视场半角内 g=1，否则 `g = max(e^{−1e6·sin²}, e^{−k·sin²})` |
| minAngleToSun | `143FECD95`..`143FECE23` | `0x3D079E4`..`0x3D07A7C` | `k = max(0, −ln max(1e-6, 0.1·x_min/(sunMult·C0))) / sin²(minAngleToSun)`，使太阳在该角度处正好降到 0.1。缺省值 20° |
| 遮挡 | `143FF0D69` | `0x3D0B501` | 强度超过 0.01 才做世界射线遮挡；这里由场景 `sun_visible` 代替 |
| 太阳计入 | `143FEFD18`、`143FF0600`..`143FF08A1` | `0x3D0B76D`..`0x3D0BB2A` | 强度超过 0.1 才计入：门内权重 1，门外用 `outGateTransparency`；门外时还加入门外集合（在选团之后）。伪距离 1e9 m、伪尺寸 8726535 m 参与门宽计算 |
| 太阳的拒斥 | 同上 | 同上 | `bandMaskToReject & sunMask` 非零时，太阳信号计入被拒部分 |
| 贡献者列表 | `143FEFCE4`、`143FF1DD3` | `0x3D0BE40`、`0x3D0CAFD` | 最多 8 个：先放门内物体，再放门外（不分辨时）或选中团的成员。只在测量有效时写出（单位 ID，该物体信号 ÷ 选中集合总信号），不含太阳 |
| 跟踪角速度上限 | `14332CB41`（10.0） | `0x3265030`，标志来自全局 `0x7D67FF5` | 难度设置 `seekerLimitTrackRate` 开（模拟）时用 `rateMax`，否则 10 rad/s |
| 跟踪门 | 2.59 报告 §6 | 状态 `+0x38` | `min(max(extent/(2·r_eff), sin(gateWidth/2)), sin(fov/2))`，extent 与 r_eff 按选中集合的信号加权 |

难度开关来自 gameparams.blk 的 `seeker{easy/medium/hard}`，dev 地址 `0xD0ADEC` 把它们复制进全局。`seekerMultUnitTrack` 关闭时（街机）是按单位 ID 跟踪的另一条路径，没有重建，`difficulty="arcade"` 会报错。

## 3. 飞机签名（`NativeAircraftInfraredSignature`）

| 项 | .86 | dev | 公式 |
|---|---|---|---|
| 发动机波段 0 | `143FBDCD0` 枚举 4 分支 | `0x3CD9690` | `Σ_e Φ_eng(c)·(1.0·T_base + 0.42·P_e)` |
| 加力波段 7 | `142FAD930`：`142FADABF`/`142FADB46`，−1.0 在 `142FADADC` | `0x2EB3BA0`：`0x2EB3D2F`/`0x2EB3DB3` | 仅当 Afterburner.Type=3：`Σ_e Φ_ab(c)·4.5·(ABmult−1)·T_base`。其他类型把 `ABmult·T_base` 计入波段 0 |
| 方向 | `143FBDF98`.. | `0x3CD9BB0`.. | 前、侧、后三个节点按后向余弦 c 线性插值 |
| 机体波段 1 | `143FBE286`..`143FBE98D` | `0x3CDA012`.. | `200·Span·Length·[K_T·T0·τ(h)·(1+0.17M²)]^10·L(h)` |
| 归一化 | 导引头加载器 `max(1,R²)/C0` | `0x3D07735` | 场景里的波段值就是 `I/C0` |

- `K_T = 1/(T0·(1+0.17·MachBase²))`，`T0=288.16`。
- `τ(h)` 是四次多项式，h 截在 18300 m。11 km 以上它比标准大气偏冷，15 km 处约 0.716，标准大气为 0.752。
- `L(h)` 是高度表，端点钳制。
- Span 与 Length 是雷达机体 RCS 公式 `0.0140697·(Length+Span)^1.9` 读的同一对单位字段（dev `0x3CD91BA`），数据取自 `aircraft_inputs.json`。

仍属假设：
- 基础推力和加力总推力沿用旧 FM 表近似。
- 喷气发动机的马力项 `P_e=0`。
- 转速平方因子 `(ω/ω_max)²` 取 1。
- Afterburner.Type 由调用方给出，默认 3。冻结的 2.59.0.27 字段子集里没有这一项；2.61.0.64 和 2.62.0.21 中所有加力喷气机都是 3。
- 喷口轴取机体 −X。
- 马赫数用仓库的标准大气计算。

## 4. 场景输入

| 键 | 含义 |
|---|---|
| `infrared_source="native_fm_structure"` | 使用上面的飞机签名，需要 `target_aircraft` 与 `target_engine` |
| `target_engine.afterburner_type` | 缺省 3 |
| `sun_direction` | 指向太阳的世界向量（Y 向上）；在地平线以下时太阳无效 |
| `sun_occluded_intervals` | `[[t0,t1],…]`，这些时段内太阳被遮挡 |
| `target_ir_extent_m` | 目标红外尺寸，参与跟踪门和分团；缺省 0，即点源 |
| `ir_seeker_settings` | `{"difficulty": "realistic"|"simulator"}` 或 `{"limit_track_rate": bool}` |

`SceneSnapshot` 新增 `sun_direction`、`sun_visible`、`target_ir_extent_m`；`SignalSource` 新增 `ir_extent_m`。缺省值都保持原有行为。

## 5. 仍未重建

- 有限尺寸边缘的角响应。
- 世界遮挡射线（由场景给出）。
- 天空背景。
- 扇区扫描与指示源。
- 街机单目标跟踪模式。
- 双色或光谱比值测量：游戏里每个热源直接带波段标签，不做这种测量。
