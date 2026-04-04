import type { Metadata, Viewport } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: '膳食助手 - 智能饮食搭配与菜谱',
  description:
    '基于图RAG与向量检索的膳食助手：帮您做吃饭决策、搭配一餐，并提供菜谱与做法。不提供精准营养数值与医疗建议。',
  keywords: '膳食助手,饮食搭配,菜谱,图RAG,烹饪助手,AI',
  authors: [{ name: '膳食助手' }],
}

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: '#0ea5e9',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="zh-CN">
      <body className="antialiased">
        <div id="root">{children}</div>
        <div id="modal-root" />
        <div id="toast-root" />
      </body>
    </html>
  )
}