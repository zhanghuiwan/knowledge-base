// The browser talks exclusively to GitHub. Never log or persist credentials.
export const OWNER = 'zhanghuiwan'
export const REPOSITORY = 'knowledge-base'
export const BRANCH = 'main'
const BASE = 'https://api.github.com'
const REPO = '/repos/' + OWNER + '/' + REPOSITORY
const PATH = /^website\/articles\/[a-z0-9]+(?:-[a-z0-9]+)*\/index\.md$/

export function articleSlug(relativePath) {
  return /^articles\/([a-z0-9]+(?:-[a-z0-9]+)*)\/index\.md$/.exec(relativePath)?.[1] || ''
}
export function articlePath(slug) {
  const path = 'website/articles/' + slug + '/index.md'
  if (!PATH.test(path)) throw new Error('无效的文章路径。')
  return path
}
export class GitHubError extends Error {
  constructor(status, message) { super(message); this.status = status }
}
async function request(path, token, options = {}) {
  const headers = { Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28' }
  if (token) headers.Authorization = 'Bearer ' + token
  if (options.body) headers['Content-Type'] = 'application/json'
  const res = await fetch(BASE + path, { ...options, headers, credentials: 'omit', redirect: 'error', cache: 'no-store' })
  if (!res.ok) {
    const messages = {
      401: '令牌无效或已过期，请重新授权。',
      403: 'GitHub 拒绝请求：请检查仓库 Contents 读写权限或 API 限额。',
      404: '文章不存在，或令牌没有对应仓库的访问权限。',
      409: '文件版本冲突。请先下载当前修改，再重新加载最新文章。',
      422: 'GitHub 拒绝提交：可能存在版本冲突、分支规则或内容校验问题。请保留当前修改。'
    }
    throw new GitHubError(res.status, messages[res.status] || 'GitHub 请求失败（HTTP ' + res.status + '）。')
  }
  return res.json()
}
export function encodeContent(value) {
  const bytes = new TextEncoder().encode(value)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
  return btoa(binary)
}
export function decodeContent(value) {
  return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(Uint8Array.from(atob(value.replace(/\s/g, '')), c => c.charCodeAt(0)))
}
export async function verifyToken(token) {
  if (!/^github_pat_[A-Za-z0-9_]+$/.test(token)) throw new Error('请输入 GitHub fine-grained personal access token。')
  const user = await request('/user', token)
  if (user.login?.toLowerCase() !== OWNER) throw new Error('仅允许知识库所有者账号授权。')
  const repo = await request(REPO, token)
  if (repo.full_name?.toLowerCase() !== OWNER + '/' + REPOSITORY || repo.permissions?.push === false) {
    throw new Error('此账号没有目标仓库的写入权限。')
  }
  // This is identity/repository verification, not proof of token write scope.
  return user.login
}
export async function readArticle(slug, token = null) {
  const path = articlePath(slug)
  const data = await request(REPO + '/contents/' + path + '?ref=' + BRANCH, token)
  if (data.type !== 'file' || data.encoding !== 'base64' || typeof data.content !== 'string' || !/^[a-f0-9]{40}$/i.test(data.sha)) throw new Error('GitHub 未返回可编辑的 Markdown 文件。')
  return { content: decodeContent(data.content), sha: data.sha }
}
export async function saveArticleFile(slug, content, sha, token) {
  const path = articlePath(slug)
  if (!token || !/^github_pat_[A-Za-z0-9_]+$/.test(token)) throw new Error('请先授权。')
  if (!/^[a-f0-9]{40}$/i.test(sha)) throw new Error('缺少文件版本，请重新加载。')
  if (typeof content !== 'string') throw new Error('文章内容无效。')
  if (new TextEncoder().encode(content).length > 1000000) throw new Error('文章超过 1 MB，请使用 GitHub 原生编辑。')
  const data = await request(REPO + '/contents/' + path, token, {
    method: 'PUT',
    body: JSON.stringify({ message: 'docs: update ' + slug, content: encodeContent(content), sha, branch: BRANCH })
  })
  if (!/^[a-f0-9]{40}$/i.test(data.content?.sha) || !/^[a-f0-9]{40}$/i.test(data.commit?.sha)) throw new Error('GitHub 返回异常，请先检查提交记录，避免重复提交。')
  return { sha: data.content.sha, commitUrl: 'https://github.com/' + OWNER + '/' + REPOSITORY + '/commit/' + data.commit.sha }
}
