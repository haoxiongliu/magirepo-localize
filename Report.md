# 框外字扣取调研与方案

## 背景

目标不是“看起来差不多”的修图，而是尽量保持原图像素不变，只把日文文本擦除并替换为中文。  
这意味着主难点不是普通翻译，而是两件事：

1. 精确找到所有日文文本，尤其是框外字。
2. 擦除时只动文字像素，尽量不引入 diffusion 风格的重绘痕迹。

现有 blank 样例本身并不完美，不能直接拿来做强监督训练，所以当前更现实的路线是“强规则 + 专项模型 + 极少量人工校验”，而不是直接训一个端到端模型。

## 现状

### 已验证的本地链路

当前仓库里已经形成了一条可跑通的两阶段流程：

1. `scripts/refine_outside_text_mask.py`
   - 用 Manga Image Translator 的 CTD 检测器找文字框。
   - 用白底连通域或可选的 YOLO 气泡分割做初步 bubble / outside 分类。
   - 保留 `overlap_only` 这类最难样本，交给第二阶段复审。

2. `scripts/review_overlap_only_with_vlm.py`
   - 第一问继续用 Qwen2.5-VL-3B 判断“是不是在对白/旁白气泡里”。
   - 只有第一问高置信度判成 bubble 时，才用第二问去排查“是不是标题栏/标签栏误判成 bubble”。
   - 第二问目前加了安全阈值，只允许在很强的标题栏形态上翻案，避免把竖排对白正文误擦掉。

3. `scripts/run_outside_text_pipeline.py`
   - 批量跑 stage1 + stage2，输出每页 overlay、mask、manifest，便于逐页复核。
   - 现在已经同步支持第二阶段的安全版复审逻辑，并且支持按 batch 喂 VLM，避免 GPU 一条一条顺序跑。

### 当前验证结果

我用 17 页样例跑了一轮完整批处理，结果目录在 `/tmp/pipeline_hybrid_all`。

- stage1 总计把 123 条判成 outside。
- stage2 总计把 outside 提升到 304 条。
- 其中 181 条是 `overlap_only` 这类难例被 VLM 重新拉回 outside。
- 额外的“标题栏误判纠正”安全版只新增了 1 条有效命中：`60原图` 里的 `灯台劇場写真部`。
- 安全阈值收窄后，`57原图` 和 `61原图` 这类椭圆对白框里的竖排正文没有再被误改判。
- batched 版整批 17 页全流程在本机 5080 上实测约 5 分 29 秒，输出结果与安全版逐页一致。

这说明：

1. Qwen2.5-VL-3B 适合做第二阶段复审。
2. 但它不适合直接接管所有 bubble/outside 判断。
3. 标题栏这类假阳性可以再抠，但必须非常保守。

### 不成功但有价值的尝试

- 直接用 PanelCleaner：对框内字偏保守，框外字漏得多。
- 直接用 MIT 的 inpaint：检测和 OCR 很好，但重绘痕迹不符合“只擦字”的目标。
- 直接让第二问覆盖所有 bubble 假阳性：会把 `57/61` 这种真正对白框里的竖排正文误伤。
- 基于特征训练小决策树：能做粗筛，但精度不够，不能单独拿来做最终判断。

## 前沿模型判断

### 1. 外部最佳尝试方向：Gemini 分割能力

Google 官方文档已经明确写了，从 Gemini 2.5 开始，模型不仅能检测对象，还能返回分割轮廓 mask；文档示例里给出的返回就是 `box_2d + mask + label` 的 JSON。  
这件事非常关键，因为你们真正缺的不是“再来一个只会说 yes/no 的 VLM”，而是“能直接给像素级 mask 的多模态模型”。

- 官方文档：[Gemini Image Understanding / Segmentation](https://ai.google.dev/gemini-api/docs/image-understanding)
- 关键点：从 Gemini 2.5 开始支持 segmentation masks；示例使用 `gemini-3-flash-preview` 返回 base64 PNG 概率图。

这条线最值得试的方式不是整页全交给 Gemini，而是：

1. 先用本地 stage1 检出文字框。
2. 只把 `overlap_only` 或低置信度难例送给 Gemini。
3. 让 Gemini 返回该候选区域的 `box_2d + mask`，再和 MIT 的 raw mask 做交集。

这样成本可控，而且不会把整页流程都绑死在外部 API 上。
仓库里也已经补了一个最小脚本 `scripts/gemini_segment.py`，可以直接把 Gemini 返回的分割结果落成单张 mask、combined mask 和 overlay。

### 2. 外部强推理裁决器：GPT-4.1 / Claude 4.x

OpenAI 官方已经把 Structured Outputs 明确写到 vision 兼容范围里，GPT-4.1 官方页也明确强调它的 image understanding 很强。  
这类模型适合做“结构化裁决”，也就是输出 JSON 分类，不适合直接做像素级擦字。

- 官方文档：[GPT-4.1](https://openai.com/index/gpt-4-1/)
- 官方文档：[Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/)

我做了一个很小的外部裁剪图测试：

- Claude Sonnet 4.6 能判对 `60原图` 的标题栏。
- Claude Sonnet 4.6 也能判对 `61原图` 的大对白框。
- 但它仍然会把 `57原图` 的椭圆对白框正文看成 caption box。
- 仓库里已经补了 `scripts/anthropic_classify_text.py`，可以直接拿裁剪图做外部对照。

结论很直接：更强外部 VLM 确实更好，但也不是“零规则就能全对”。

### 3. 开源本地上限：Qwen2.5-VL 7B / 72B

Qwen 官方博客明确强调 Qwen2.5-VL 具备：

- 文档与版式理解能力；
- 较稳的 JSON 输出；
- 视觉定位能力（bounding boxes / points）。

- 官方博客：[Qwen2.5-VL](https://qwenlm.github.io/blog/qwen2.5-vl/)

这说明在“不开商业 API”的前提下，Qwen2.5-VL 7B / 72B 仍然是最值得继续试的开源路线。  
我已经确认 `ay8803` 可用，但远端运行时访问 Hugging Face 失败，所以这轮没有把 7B/72B 实测跑起来。

### 4. OCR 替代线：PaddleOCR 3.0

PaddleOCR 3.0 官方文档显示它在多文字类型、复杂手写体和文档解析上都比上一代更强。  
但你们当前真正的瓶颈不是“有没有 OCR”，而是“识别到以后怎么判断是不是框外字”。

- 官方文档：[PaddleOCR 3.0](https://www.paddleocr.ai/v3.0.0/)

所以它更适合作为对照基线，不适合作为当前主线替代。

## 为什么不建议把 diffusion / generative edit 当主线

OpenAI 官方图像生成文档自己就写了：

- 文本放置仍然会不稳定；
- 结构化构图下的精确摆放仍然有困难。

- 官方文档：[OpenAI Image Generation Limitations](https://developers.openai.com/api/docs/guides/image-generation)

这和你们的目标是冲突的。  
你们不是要“生成一张看上去像原图的图”，而是要“保留原图，只删掉文字”。  
因此 generative edit 最多只能做复杂纹理场景下的兜底，不应该做主路径。

## 建议方案

### 推荐主线

我建议把方案定成下面这个组合：

1. **文本检测与像素级 text mask**
   - 继续用 MIT CTD + `complete_mask`。
   - 这部分已经满足“只擦字像素”的要求。

2. **框外字判定**
   - stage1 继续用现有白底连通域 / YOLO 气泡粗分。
   - stage2 继续只审 `overlap_only`。
   - 本地默认继续用 Qwen2.5-VL-3B。
   - 对“bubble 假阳性翻案”保持保守，只在强标题栏形态上启用。

3. **外部模型接入优先级**
   - 第一优先级：Gemini segmentation，用在最难候选上拿 mask。
   - 第二优先级：GPT-4.1 或 Claude 4.x 做结构化裁决。
   - 第三优先级：更大号 Qwen2.5-VL（7B/72B）作为不开商业 API 的本地上限。

4. **擦除**
   - 已经有 mask 的地方优先走非 diffusion 的局部修补。
   - diffusion / image edit 只做少量人工确认后的特殊页。

### 近期执行顺序

1. 先把当前本地链路作为默认 baseline 固定下来。
2. 再接 Gemini segmentation 的最小可用实验，只处理 `overlap_only`。
3. 如果 Gemini 结果稳定，再决定要不要把它上升成默认第三阶段。
4. 同时在 `ay8803` 上补一轮 Qwen2.5-VL-7B/72B 测试，前提是解决远端 Hugging Face 访问。

## 结论

现阶段最靠谱的答案不是“换一个更大的 diffusion 模型”，而是：

- 用本地强规则把候选集合缩小；
- 用像素级 text mask 保证擦除边界；
- 用 VLM 只处理真正困难的 bubble / outside 判定；
- 真要上外部能力，优先试 Gemini 的 segmentation，而不是普通 image edit。
