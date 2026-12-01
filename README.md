# 技术知识库

一个以 Markdown 为内容源的轻量知识库。网站使用 VitePress 构建，通过 GitHub Pages 发布；AI 工具可以直接读取仓库中的 Markdown 原文。

## 目录结构

```text
knowledge-base/
├── AGENTS.md
├── README.md
├── package.json
├── skills/                 # 项目规则、文章模板和任务指引
├── tests/                  # 编辑器单元和浏览器测试
├── .github/workflows/      # 自动测试、Pages 构建与发布
└── website/                # VitePress 网站
    ├── .vitepress/         # 配置、主题和网页内 Markdown 编辑器
    ├── public/             # 公共静态资源与 llms.txt
    ├── index.md            # 网站首页
    └── articles/           # 所有知识文章
        └── <article>/
            ├── index.md
            └── assets/     # 该文章专属图片和附件（按需创建）
```

## 本地运行

需要 Node.js 20 或更高版本。

```bash
npm install
npm run dev
```

构建和预览：

```bash
npm run build
npm run preview
```

## 新建文章

1. 阅读 `AGENTS.md` 和 `skills/` 中与任务相关的指引。
2. 在 `website/articles/` 下新建一个英文短横线命名的文章目录。
3. 在目录中创建 `index.md`；文章图片放在同目录的 `assets/` 中。
4. 更新 `website/articles/index.md` 和 `website/.vitepress/config.mts` 中的侧边栏。
5. 执行 `npm run build` 检查。

## 在线文章编辑

文章页提供两个入口：

- **网页内编辑**：双栏 Markdown 编辑器，支持实时预览、下载和直接通过 GitHub REST API 提交 Markdown。
- **在 GitHub 上编辑本文**：使用 VitePress Edit Link 跳转 GitHub 原生编辑器。

Markdown 仍然是唯一内容源。所有部署只使用 GitHub Pages 和 GitHub Actions，无独立后端、数据库或其他云服务。

### 一次性创建编辑令牌

1. 登录仓库所有者账号，在 [GitHub 创建 fine-grained personal access token](https://github.com/settings/personal-access-tokens/new)。
2. Token name 填 knowledge-base-editor，有效期建议 30–90 天，Resource owner 选 zhanghuiwan。
3. Repository access 选择 Only select repositories，只选 knowledge-base。
4. Repository permissions 中 Contents 选 Read and write，Metadata 保持 Read-only，其他权限不必开启。
5. Generate token 后将令牌保存在自己的密码管理器。不要发给他人，不要写入源码、仓库、GitHub Actions Secrets 或网址。

### 日常使用

打开任意文章，点击“网页内编辑”。无需授权即可加载、修改、预览和下载 Markdown。点击“编辑授权”，输入令牌并验证身份；确认修改后点“保存到 GitHub”，直接创建 main 分支的 Commit。GitHub Actions 自动构建发布。刷新或关闭网页后需要重新输入令牌，退出授权也会清除内存中的令牌。

身份验证不代表已确认令牌的 Contents 写入权限，实际写入由 GitHub 检查。保存时携带初始文件 SHA，版本冲突会保留当前修改，可先下载，再重新加载合并。每次提交成功后可通过 Commit 链接查看版本。

安全边界：令牌只保存在运行内存，不持久化、不记录日志、不放入 URL。浏览器脚本仍有读取内存的风险；令牌的 Contents 权限作用于整个所选仓库，前端路径限制不是服务端安全边界。只在可信的站点及浏览器环境输入，短期授权、用完退出，泄露时立即在 GitHub 撤销。无需令牌时可使用 GitHub 原生编辑器。

### 编辑器测试

`npm run test:editor` 执行 API 模拟测试。浏览器测试先运行 `npx playwright install chromium`，再执行 `npm run build` 与 `npm run test:editor:browser`。测试使用模拟 GitHub API，不需要真实令牌，也不会写入真实仓库。

## 发布

推送到 `main` 分支后，GitHub Actions 会自动安装依赖、构建 VitePress 并部署到 GitHub Pages。

首次发布前，需要在 GitHub 仓库的 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。

当前仓库名预设为 `knowledge-base`，对应站点地址：

`https://zhanghuiwan.github.io/knowledge-base/`