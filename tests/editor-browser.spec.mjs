import { test, expect } from '@playwright/test'
const token = 'github_pat_test_only'
const original = '# 原文章\n\n这里有中文。\n'
const sha = 'a'.repeat(40)
const nextSha = 'b'.repeat(40)
const commit = 'c'.repeat(40)
const base = 'http://127.0.0.1:4173/knowledge-base/'
async function setup(page) {
  const state = { puts: [], status: 200, content: original, sha }
  await page.route('https://api.github.com/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    let data
    let status = 200
    if (path === '/user') data = {login:'zhanghuiwan'}
    else if (path === '/repos/zhanghuiwan/knowledge-base') data = {full_name:'zhanghuiwan/knowledge-base',permissions:{push:true}}
    else if (path === '/repos/zhanghuiwan/knowledge-base/contents/website/articles/deimv2/index.md') {
      if (request.method() === 'PUT') {
        state.puts.push({body:request.postDataJSON(),auth:request.headers().authorization})
        status = state.status
        data = status === 200 ? {content:{sha:nextSha},commit:{sha:commit}} : {}
        if (status === 200) { state.content = Buffer.from(request.postDataJSON().content,'base64').toString('utf8'); state.sha = nextSha }
      } else data = {type:'file',encoding:'base64',content:Buffer.from(state.content).toString('base64'),sha:state.sha}
    } else { status = 404; data = {} }
    await route.fulfill({status,json:data,headers:{'access-control-allow-origin':'*','access-control-allow-headers':'*','access-control-allow-methods':'GET,PUT,OPTIONS'}})
  })
  await page.goto(base + 'articles/deimv2/')
  await page.getByRole('button',{name:'网页内编辑'}).click()
  await expect(page.locator('.cm-content')).toContainText('原文章')
  return state
}
async function authorize(page) {
  await page.getByRole('button',{name:'编辑授权'}).click()
  await page.getByLabel('GitHub 细粒度访问令牌').fill(token)
  await page.getByRole('button',{name:'验证身份'}).click()
  await expect(page.getByText('已授权：zhanghuiwan')).toBeVisible()
}
async function edit(page, value) {
  const editor = page.locator('.cm-content')
  await editor.click()
  await editor.press('ControlOrMeta+a')
  await page.keyboard.insertText(value)
}
test('actual article route, native editor link, preview, authorization and save', async ({page}) => {
  const state = await setup(page)
  await expect(page.getByRole('link',{name:'GitHub 原生编辑'})).toHaveAttribute('href','https://github.com/zhanghuiwan/knowledge-base/edit/main/website/articles/deimv2/index.md')
  const source = '# 修改后的文章 🌱\n\n$$x^2$$\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n~~~mermaid\nflowchart TD\n A --> B\n~~~\n'
  await edit(page,source)
  await expect(page.locator('.kb-editor-preview h1')).toHaveText('修改后的文章 🌱')
  await expect(page.locator('.kb-editor-preview table')).toBeVisible()
  await expect(page.locator('.kb-editor-preview svg').first()).toBeVisible()
  await authorize(page)
  expect(state.puts).toHaveLength(0)
  await page.getByRole('button',{name:'保存到 GitHub'}).click()
  await expect(page.getByRole('link',{name:'查看本次 Commit'})).toHaveAttribute('href','https://github.com/zhanghuiwan/knowledge-base/commit/'+commit)
  expect(state.puts).toHaveLength(1)
  expect(state.puts[0].auth).toBe('Bearer '+token)
  expect(state.puts[0].body.sha).toBe(sha)
  expect(state.puts[0].body.branch).toBe('main')
  expect(Buffer.from(state.puts[0].body.content,'base64').toString('utf8')).toBe(source)
  await expect(page.getByText('未保存',{exact:true})).toHaveCount(0)
  expect(await page.evaluate(t => Object.values(localStorage).concat(Object.values(sessionStorage)).some(v=>v.includes(t)),token)).toBe(false)
  await page.reload()
  await page.getByRole('button',{name:'网页内编辑'}).click()
  await expect(page.getByText('未授权 · 可直接预览')).toBeVisible()
})
test('conflict and expired token keep unsaved text, reload asks before discard', async ({page}) => {
  const state = await setup(page)
  await authorize(page)
  await edit(page,'# 不可丢失的修改\n')
  state.status=409
  await page.getByRole('button',{name:'保存到 GitHub'}).click()
  await expect(page.getByText(/文件版本冲突/)).toBeVisible()
  await expect(page.locator('.cm-content')).toContainText('不可丢失的修改')
  await expect(page.getByText('未保存',{exact:true})).toBeVisible()
  state.status=401
  await page.getByRole('button',{name:'保存到 GitHub'}).click()
  await expect(page.getByText(/令牌无效或已过期/)).toBeVisible()
  await expect(page.getByText('未授权 · 可直接预览')).toBeVisible()
  page.once('dialog',d=>d.dismiss())
  await page.getByRole('button',{name:'重新加载'}).click()
  await expect(page.locator('.cm-content')).toContainText('不可丢失的修改')
})
test('mobile source and preview tabs, no editor on article overview', async ({page}) => {
  await page.setViewportSize({width:390,height:844})
  await setup(page)
  await page.getByRole('button',{name:'实时预览',exact:true}).click()
  await expect(page.locator('.kb-editor-preview h1')).toHaveText('原文章')
  await expect(page.locator('.cm-content')).not.toBeVisible()
  await page.getByRole('button',{name:'关闭编辑器'}).click()
  await page.goto(base+'articles/')
  await expect(page.getByRole('button',{name:'网页内编辑'})).toHaveCount(0)
})
