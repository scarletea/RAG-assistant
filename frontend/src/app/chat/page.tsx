import { Suspense } from 'react'
import ChatPageClient from './ChatPageClient'

function ChatLoading() {
  return (
    <div className="h-screen flex items-center justify-center bg-gradient-to-br from-blue-50 via-white to-purple-50">
      <p className="text-sm text-gray-500">加载中…</p>
    </div>
  )
}

export default function ChatPage() {
  return (
    <Suspense fallback={<ChatLoading />}>
      <ChatPageClient />
    </Suspense>
  )
}
