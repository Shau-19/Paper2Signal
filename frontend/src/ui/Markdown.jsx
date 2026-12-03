// One renderer for every model answer (global and deep chat).
// react-markdown never renders raw HTML, so text echoed from a PDF can't
// inject markup; maths goes through KaTeX, tables through GFM.
import { memo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism'
import { Copy, Check, BookmarkPlus, FileText } from 'lucide-react'

// [[page:27]] → chip that jumps the PDF; [[section:5.2.3 Audio-Visual QA]] → label chip.
// \( \) and \[ \] become $ / $$ so remark-math sees every formula.
function prepare(text) {
  return (text || '')
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => `$$${m}$$`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => `$${m}$`)
    .replace(/\[\[page:\s*(\d+)\]\]/gi, (_, p) => `[p.${p}](#cite-page-${p})`)
    .replace(/\[\[section:\s*([^\]]+)\]\]/gi, (_, s) => {
      const name = s.trim()
      const short = (name.match(/^[\dA-H](?:\.\d+)*/)?.[0]) || (name.length > 22 ? name.slice(0, 20) + '…' : name)
      return `[§ ${short}](#cite-sec-${encodeURIComponent(name)})`
    })
}

export function CodeBlock({ lang, code, onSave }) {
  const [copied, setCopied] = useState(false)
  const [saved, setSaved] = useState(false)
  return (
    <div className="code">
      <div className="code-head">
        <span className="kicker">{lang || 'code'}</span>
        {onSave && (
          <button className="btn btn-ghost btn-sm" onClick={() => { onSave({ code, lang }); setSaved(true) }} disabled={saved}>
            <BookmarkPlus size={14} aria-hidden /> {saved ? 'Saved' : 'Save to library'}
          </button>
        )}
        <button className="btn btn-ghost btn-sm" onClick={() => { navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1600) }}>
          {copied ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />} {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <SyntaxHighlighter language={lang || 'text'} style={oneDark} wrapLongLines={false}
        customStyle={{ margin: 0, background: 'transparent', fontSize: 13, lineHeight: 1.6, padding: '14px 16px' }}>
        {code}
      </SyntaxHighlighter>
    </div>
  )
}

function Markdown({ text, onCitePage, onSaveCode }) {
  const components = {
    a({ href = '', children }) {
      if (href.startsWith('#cite-page-')) {
        const page = Number(href.slice(11))
        return (
          <button type="button" className="cite" onClick={() => onCitePage?.(page)}
            title={onCitePage ? `Open page ${page} in the PDF` : `Page ${page}`}>
            <FileText size={11} aria-hidden />{children}
          </button>
        )
      }
      if (href.startsWith('#cite-sec-')) {
        return <span className="cite sec" title={decodeURIComponent(href.slice(10))}>{children}</span>
      }
      return <a href={href} target="_blank" rel="noreferrer">{children}</a>
    },
    pre({ children }) {
      const el = Array.isArray(children) ? children[0] : children
      const lang = /language-(\w+)/.exec(el?.props?.className || '')?.[1]
      const code = String(el?.props?.children ?? '').replace(/\n$/, '')
      return <CodeBlock lang={lang} code={code} onSave={onSaveCode} />
    },
  }
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[[rehypeKatex, { throwOnError: false }]]}
        components={components}>
        {prepare(text)}
      </ReactMarkdown>
    </div>
  )
}

export default memo(Markdown)
