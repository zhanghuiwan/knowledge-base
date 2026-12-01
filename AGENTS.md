# 知识库项目说明（AI 工作规则）

## 项目目标

本项目是一个以 Markdown 为唯一知识内容来源的个人知识库，主要提供三种能力：

1. 用户通过网站阅读知识文章。
2. 用户在文章页通过网页内编辑器或 GitHub 原生编辑器修改文章。
3. AI 工具直接读取 GitHub 仓库中的 Markdown，检索知识并回答问题。

网站负责文章阅读，也提供受 GitHub 身份验证保护的在线 Markdown 编辑入口；Markdown 仍是唯一内容源，不引入数据库或第二份内容存储。

## 目录说明

- `skills/`：存放供 AI 按需读取的项目 Skill 和操作指引。
- `website/`：VitePress 网站源代码及知识文章。
- `website/articles/`：所有文章统一放在这里，不按领域建立分类目录。
- `website/.vitepress/`：网站配置、主题和样式。
- `.github/workflows/`：GitHub Actions 构建与发布流程。

## 任务指引

开始任务前先判断任务类型，再阅读对应文件，不要无差别加载全部 Skill：

- 新建文章或修改文章：阅读 `skills/knowledge-article.md`。
- 阅读、总结视觉领域论文，或解释视觉模型架构、训练、推理与实验：阅读 `skills/vision-model-study.md`。
- 将视觉模型研究整理成知识库文章：同时阅读 `skills/vision-model-study.md` 和 `skills/knowledge-article.md`；前者规定研究内容与技术深度，后者规定 Markdown 编写、公式、图表和发布规范。
- 修改网站布局、样式或网站配置：阅读 `skills/website-design.md` 和 `skills/modify-website.md`。
- 同时涉及文章和网站：阅读 `skills/knowledge-article.md`，并按需阅读网站相关 Skill。

## 内容管理规则

1. 所有知识文章使用 Markdown。
2. 一篇文章对应一个独立文件夹，正文统一命名为 `index.md`。
3. 文章图片和附件放在该文章目录下的 `assets/` 中；没有资源时不必创建空目录。
4. 所有文章文件夹直接放在 `website/articles/` 下，不创建领域分类子目录。
5. 新建或删除文章时，同步更新 `website/articles/index.md` 和 VitePress 侧边栏配置。
6. 文章之间使用站内相对链接；图片使用相对路径。
7. 修改已有文章时保留原有技术含义、公式、代码和图表。用户没有要求重写时，不擅自改写正文。
8. 不重复创建已有主题的文章。先查看 `website/articles/index.md`，必要时搜索文章正文。
9. Markdown 源文件是知识内容的唯一可信来源；不要把构建生成的 HTML 当作原始知识。
10. 文章的写作、公式、代码、图表和发布检查统一遵循 `skills/knowledge-article.md`。

## 网站维护规则

1. 网站使用 VitePress，依赖和命令统一由根目录 `package.json` 管理。
2. 网站提供文章浏览、目录导航、全文搜索，以及用户明确要求的网页内 Markdown 编辑和 GitHub 原生编辑入口；不增加个人介绍、友链、评论或数据库。
3. 页面布局和视觉调整遵循 `skills/website-design.md`。
4. 修改文章显示样式时优先调整 `website/.vitepress/theme/custom.css`，不要为了小改动引入大型 UI 框架。
5. 保持桌面端阅读体验，同时确保窄屏下导航、代码块、表格和公式可用。
6. GitHub Pages 项目站点的 `base` 当前配置为 `/knowledge-base/`。如果仓库改名或改为自定义域名，必须同步检查该配置。
7. 网页内编辑只能修改 `website/articles/<slug>/index.md`；使用仅授权本仓库的细粒度 PAT；令牌不得写入前端源码、静态资源、日志、URL、浏览器持久化存储或 Git 仓库，只可暂存在运行内存中。
8. 网页内编辑直接调用 GitHub REST API，检查所有者身份和文章路径，使用文件 SHA 做冲突检测；GitHub 服务端负责实际写权限校验。保持纯 GitHub Pages / GitHub Actions 部署，不引入外部后端。前端路径校验不能限制令牌自身的仓库级权限。
9. 编辑器预览不得改变 Markdown 原文；不要将渲染后的 HTML 作为文章内容提交。

## 完成任务前的检查

修改完成后尽可能执行：

1. 检查 Markdown 代码围栏是否成对、图片路径和站内链接是否有效。
2. 运行 `npm run test:editor`、`npm run build`；修改编辑器时运行 `npm run test:editor:browser`（先安装 Playwright Chromium）。
3. 如果构建失败，先修复再提交；如果因网络或环境限制无法安装依赖，必须明确说明没有完成本地构建验证。
4. 汇报实际修改的文件、验证结果和仍需用户操作的事项，不要声称未执行的检查已经通过。
