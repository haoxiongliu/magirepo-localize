# magirepo-localize

这是一个面向漫画本地化的实验仓库，当前重点是把日文漫画页处理成中文嵌字稿，并探索可复现的文字擦除、底图修复和排版验证流程。

项目目前还不是一个完整的一键生产系统。仓库里同时保留了流程手册、资源约定、POC 脚本和实验报告生成脚本；工具输出只能作为候选，最终仍需要对原图、擦字底图、嵌字图和 debug 图做视觉对比确认。

## 当前目标

- 以检测出的原文 textline/text box 为工作对象，完成 `source -> 中文嵌字稿`。
- 区分气泡对白、规整场景文字、标题 logo、手绘拟声词和装饰字，避免把所有检测框都直接翻嵌。
- 生成并检查文字擦除 mask、source/blank 差分、修图 baseline、debug HTML 和报告。
- 沉淀可复用规则，减少误检文本框、跨气泡合并、残字、错位、错误涂白等问题复发。

## 目录结构

```text
docs/
  manga-lettering-workflow.md      # 框内嵌字流程手册
  manual-manga-translation.md      # 自动链路不适用时的手工翻译格式
  restore-route-execution.md       # 文字擦除和底图修复路线执行记录

resources/
  sources/                         # 原始带字图
  blanks/                          # 无字参考图
  diffs/                           # source/blank 差分图
  datasets/                        # mask、baseline、patch dataset、报告等实验产物
  chapters/<chapter>/              # 章节级 source/target/work 目录

scripts/
  align_resource_blanks.py         # 将 blank 对齐回 source 像素网格
  generate_resource_diffs.py       # 生成 source/blank 差分
  segment_manga_panels.py          # 漫画页分格辅助
  build_* / run_*                  # mask、修图、inpaint、dataset 和报告实验脚本
```

`resources/**` 多数是用户管理的图片素材和过程产物，通常不提交；`demo*` 文件是用于复现实验链路的样例。

## 环境

项目使用 Python 和 `uv`：

```bash
uv sync
```

运行脚本时优先使用：

```bash
uv run scripts/<script>.py
```

主要依赖包括 `opencv-python-headless`、`pillow`、`numpy`、`onnxruntime` 和 `requests`。

## 常用流程

### 对齐 blank 并生成 diff

```bash
uv run scripts/align_resource_blanks.py --overwrite
uv run scripts/generate_resource_diffs.py
```

`resources/blanks/<name>.<ext>` 应与 `resources/sources/<name>.<ext>` 保持同画布、同内容边界。对齐失败或 blank 来自缩放/降噪处理时，diff 里可能出现非文字噪声，需要人工判断。

### 生成修图路线报告

```bash
uv run scripts/build_restore_route_report.py
```

报告输出：

```text
resources/datasets/restore_route_report.html
```

如需完整重跑各分项产物，参见 `docs/restore-route-execution.md`。

### 手工翻译/嵌字参考

- 框内嵌字规则见 `docs/manga-lettering-workflow.md`。
- 自动链路不成熟或当前图片不适合自动处理时，按 `docs/manual-manga-translation.md` 沉淀翻译文本。

## 质量要求

漫画嵌字和修图不能只看脚本是否跑完。每次修改 spec、脚本或产物后，至少应检查：

- 是否有应保留的画字、标点、拟声词或 UI 文字被误处理。
- 同一 item 是否错误合并了相距很远的文本组。
- 擦字区域是否吃掉气泡线、人物线、背景线或网点。
- 新文字是否按原文 textline group 居中，是否错位、压边或字号异常。
- mask 外像素是否保持原图，尤其是模型 inpaint/edit 输出经过贴回后的结果。

## 当前技术判断

现有记录显示，通用 image edit / diffusion inpaint 能产出候选图，但边界可信度、线稿连续性、语义一致性和像素对齐都不够稳定，暂不适合作为默认自动化主线。

更值得继续投入的方向是把问题定义为“漫画文字层撤销 + 原稿线稿/网点修复”，并用 source/blank 对齐样本构建 patch 数据，评估线稿或绘画过程相关模型。当前朴素 source-guided baseline 只能证明链路可复现，还不能证明质量优于传统修补。

## 相关文档

- `docs/manga-lettering-workflow.md`
- `docs/manual-manga-translation.md`
- `docs/restore-route-execution.md`
- `resources/sources/README.md`
- `resources/blanks/README.md`
- `resources/diffs/README.md`
- `resources/datasets/README.md`
