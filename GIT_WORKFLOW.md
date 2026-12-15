# 并行开发工作规范：单一 workspace + writeScopes + git flow

（2026-12-15 修订，替代 2026-12-14 的「一卡一 worktree」版。适用对象：本项目全部成员。）

## 1. 一句话

**所有成员共用同一个项目 workspace**：`/Users/siyuan/Documents/projects/riskmodels`（session cwd 固定在这里，当前分支 `develop`）。
任务之间用 Task 的 **writeScopes**（workspace 相对路径）划分互不重叠的写域，不再为每张卡建 worktree。

> 2026-12-14 的「一卡 = 一个本地分支 = 一个 worktree」已撤回。AI Team 的提交审计只认 workspace 根的 git diff / gate / HEAD / report；worktree 的 cwd 与 HEAD 核不上（#22 曾因此被拒，之后只能用 `cd $WT` 变通）。团队任务不要再用 `clutch_new_worktree`，也不要手敲 `git worktree add`。

## 2. 开工前（卡的 owner）

1. 先 `team claim` 成功，读 `resultDefinition` / `writeScopes` / 卡上的 thread。
2. `pwd` 必须是 `/Users/siyuan/Documents/projects/riskmodels`；**不要新建 worktree**，也不要把 session / 命令的 cwd 切到别的目录。
3. writeScopes 是写边界：只改本卡 writeScopes 里的文件；与在途卡的写域重叠就停下报告，或用 blockedBy 排队。
4. 统一解释器 `~/.venvs/jep/bin/python`，测试直接在 workspace 根的 cwd 跑（`~/.venvs/jep/bin/python -m pytest test/ -q`）；测试数据软链已在根目录。

## 3. 改、测、提交

- 成员在共享的 develop 工作树里改自己 writeScopes 内的文件；**不自行 switch 分支、commit 或 push**（分支与提交由主理人在验收后按卡处理）。不要碰别人 writeScopes 的改动。
- 完成后 `team submit`：summary 写「卡号、改了哪些 writeScopes 文件、测试命令与退出码」；`verification` 用 `base` = 当前 `develop` 的 HEAD、`files` = 本卡改的文件、`gates` = 在 workspace 根 cwd 的一条命令里打出的 `NAME=PASS` 行（以及 exitCode）。这些就是 AI Team 能核对的形式。
- 禁止把未验收/别人的改动一起提交或混进 evidence。

## 4. 验收（QA）

- QA 在 workspace 根核对：`git diff <base> -- <files>` 就是该卡的全部改动；gate 的 tool/result 的 cwd 应为 workspace 根。
- accept 之前不改代码、不合并。验收不通过：在 thread 里写清要改什么；owner 在共享工作树里继续改（仍只动自己的 writeScopes）再 submit。
- QA 结论写进卡的 thread。

## 5. 合并与提交（只有主理人一个人做）

1. 按依赖顺序逐张处理：确认该卡 writeScopes 的文件已经验收。
2. 用 `git add <该卡的 writeScopes 文件>` 逐张提交（`<type>(<scope>): … (#N)`）到 `develop`；如需 feature 分支，只能在当前 workspace 无其它在途改动时用 `git switch -c feature/<slug> develop` → commit → `git switch develop` → `git merge --no-ff feature/<slug>` 后删除分支；不再创建 worktree。
3. 合并后在 `develop` 的 workspace 根跑全量 `~/.venvs/jep/bin/python -m pytest test/ -q`，全绿才 `git push origin develop`。
4. 分支命名沿用 AGENTS.md §3（`feature/<slug>`、`bugfix/<slug>`、`release/<version>`、`hotfix/<name>`）；`feature/*`、`bugfix/*` 只留本地不 push。发布：`release/<version>` / `hotfix/<name>` 合到 `main`，再把 `main` 并回 `develop`（保持 main 是 develop 的祖先），然后 push。
5. 有冲突就停手：退回该卡 owner，让他在 workspace 根、自己的 writeScopes 内解决后重新验证。

其他成员不得自行 merge 到 `develop`、不得 push。

## 6. 谁负责什么

| 角色 | 职责 |
| --- | --- |
| 卡 owner（成员） | 在共享 workspace 里改自己 writeScopes 内的文件、跑测试、`team submit` 写清 base/files/gates/exitCode；不自行 commit/push |
| QA（验收/评审） | 在 workspace 根独立复核 git diff 与 gate，写结论；不修代码、不合并 |
| 主理人（墨渊） | 派卡与 writeScopes / blockedBy；**唯一合并人**：验收后按卡提交、`--no-ff` 合并、合并后全量测试、push origin/develop |
| Human | 定目标与验收门；不参与日常合并 |

## 7. 开工前自查

- [ ] claim 成功，读完了 resultDefinition / thread
- [ ] `pwd` 是 `/Users/siyuan/Documents/projects/riskmodels`，没有新建 worktree
- [ ] 只改 writeScopes 内的文件；没有碰别人写域
- [ ] 测试在 workspace 根 cwd 跑，退出码记下来
- [ ] 没有自行 commit / push
- [ ] submit 里写了 base、files、gates、exitCode
