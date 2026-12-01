# 网站修改指引
1. 先检查 VitePress 配置、主题和相关页面。
2. 保持 Markdown 为唯一知识内容来源。
3. 修改导航时同步检查文章总览和侧边栏。
4. GitHub Pages 项目站点 base 默认为 /knowledge-base/，仓库改名时同步修改。
5. 完成后运行 npm run build，并检查首页、文章页、搜索、公式和 Mermaid。

6. 编辑器保持纯 GitHub 部署，使用运行内存中的细粒度 PAT 和 GitHub Contents API；保留原生编辑链接。
7. 修改编辑器后执行 npm run test:editor 和 npm run test:editor:browser，验证授权、加载、保存、冲突保护和移动端；真实令牌由用户自行输入，不得索取或提交。
