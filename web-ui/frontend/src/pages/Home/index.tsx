import React, { useState, useEffect, useRef } from 'react'
import { observer } from 'mobx-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeRaw from 'rehype-raw'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import {
    MessageCircle,
    Send,
    Plus,
    Trash2,
    RotateCcw,
    Loader2,
    Zap,
    ShieldCheck,
    GitCompare,
    Paperclip,
} from 'lucide-react'
import {
    Button,
    ScrollArea,
    Textarea,
    Separator,
    Avatar,
    AvatarFallback,
} from '../../components/ui'
import { storeGlobalUser } from '../../store/globalUser'
import { SERVER_URL } from '../../utils'
import RetrievalInfo from '../../components/RetrievalInfo'
import RetrievalHyperGraph from '../../components/RetrievalHyperGraph'

const USER_ICON_SRC = '/icons/user.svg'
const AI_ICON_SRC = '/icons/ai.svg'

const IconImage = ({ src, alt }) => (
    <img src={src} alt={alt} className="w-5 h-5" />
)

const HyperRAGHome = () => {
    // State
    const [conversations, setConversations] = useState([])
    const [activeConversationId, setActiveConversationId] = useState('')
    const [inputValue, setInputValue] = useState('')
    const [answerMode, setAnswerMode] = useState('think')
    const [activePromptActions, setActivePromptActions] = useState([])
    const [isLoading, setIsLoading] = useState(false)
    const messagesEndRef = useRef(null)
    const messageIdRef = useRef(0)

    // Storage keys
    const STORAGE_KEYS = {
        CONVERSATIONS: 'hyperrag_conversations_v2',
        ACTIVE_ID: 'hyperrag_active_conversation_v2'
    }

    const allModes = [
        { value: 'llm', label: '快速', icon: (props) => <IconImage src={AI_ICON_SRC} alt="AI" {...props} />, color: 'bg-yellow-500' },
        { value: 'robust-hyper', label: '思考', icon: ShieldCheck, color: 'bg-emerald-500' },
        { value: 'hyper', label: 'Hyper-RAG', icon: Zap, color: 'bg-purple-500' },
    ]

    const promptActions = [
        // { id: 'plan', label: '方案生成', prompt: '请给出可执行方案，并列出步骤。' },
        // { id: 'translate', label: '翻译', prompt: '请将回答翻译为英文。' },
        // { id: 'summary', label: '要点', prompt: '请用要点列表总结。' }
    ]

    // 获取模式标签的函数
    const getModeLabel = (roleValue) => {
        if (roleValue === 'user') {
            return '用户'
        }
        const mode = allModes.find(m => m.value === roleValue)
        return mode ? mode.label : roleValue
    }

    const togglePromptAction = (actionId) => {
        setActivePromptActions(prev => (prev[0] === actionId ? [] : [actionId]))
    }

    const buildPrompt = (userMessage) => {
        const selectedPrompts = 
            promptActions
            .filter(action => activePromptActions.includes(action.id))
            .map(action => action.prompt)

        if (selectedPrompts.length === 0) {
            return userMessage
        }

        return `${selectedPrompts.join('\n')}

${userMessage}`
    }

    const sanitizeContent = (content) => {
        if (!content) {
            return ''
        }
        return content
            .replace(/\n?---\n\*Mode:.*?\*/g, '')
            .replace(/Mode:\s*Hyper-RAG/gi, '')
    }

    // Utility functions
    const saveToStorage = () => {
        localStorage.setItem(STORAGE_KEYS.CONVERSATIONS, JSON.stringify(conversations))
        localStorage.setItem(STORAGE_KEYS.ACTIVE_ID, activeConversationId)
    }

    const loadFromStorage = () => {
        try {
            const savedConversations = localStorage.getItem(STORAGE_KEYS.CONVERSATIONS)
            const savedActiveId = localStorage.getItem(STORAGE_KEYS.ACTIVE_ID)

            if (savedConversations) {
                const parsed = JSON.parse(savedConversations)
                const usedIds = new Set()
                const normalized = parsed.map((conv) => {
                    const normalizedMessages = (conv.messages || []).map((msg, index) => {
                        const baseId = msg.id ?? `${Date.now()}-${index}`
                        let nextId = String(baseId)
                        let suffix = 0
                        while (usedIds.has(nextId)) {
                            suffix += 1
                            nextId = `${baseId}-${suffix}`
                        }
                        usedIds.add(nextId)
                        return {
                            ...msg,
                            id: nextId
                        }
                    })
                    return {
                        ...conv,
                        messages: normalizedMessages
                    }
                })

                setConversations(normalized)

                if (savedActiveId && normalized.find((c) => c.id === savedActiveId)) {
                    setActiveConversationId(savedActiveId)
                } else if (normalized.length > 0) {
                    setActiveConversationId(normalized[0].id)
                }
            } else {
                // Create default conversation
                const defaultConv = {
                    id: 'default',
                    title: `对话 ${new Date().toLocaleString('zh-CN', { hour12: false })}`,
                    messages: [],
                    createdAt: new Date()
                }
                setConversations([defaultConv])
                setActiveConversationId('default')
            }
        } catch (error) {
            console.error('Failed to load from storage:', error)
        }
    }

    const createNewConversation = () => {
        const newConv = {
            id: Date.now().toString(),
            title: `对话 ${new Date().toLocaleString('zh-CN', { hour12: false })}`,
            messages: [],
            createdAt: new Date()
        }
        setConversations(prev => [newConv, ...prev])
        setActiveConversationId(newConv.id)
    }

    const deleteConversation = (id) => {
        setConversations(prev => prev.filter(c => c.id !== id))
        if (activeConversationId === id) {
            const remaining = conversations.filter(c => c.id !== id)
            if (remaining.length > 0) {
                setActiveConversationId(remaining[0].id)
            } else {
                createNewConversation()
            }
        }
    }

    const clearAllChats = () => {
        setConversations([])
        createNewConversation()
    }

    const activeConversation = conversations.find(c => c.id === activeConversationId)

    const addMessage = (content, role, extraData = null) => {
        messageIdRef.current += 1
        const uniqueId = `${Date.now()}-${messageIdRef.current}`
        const newMessage = {
            id: uniqueId,
            content,
            role,
            timestamp: new Date(),
            // 添加检索信息字段
            entities: extraData?.entities || [],
            hyperedges: extraData?.hyperedges || [],
            text_units: extraData?.text_units || [],
            // 新增对比模式字段
            isCompare: extraData?.isCompare || false,
            compareResults: extraData?.compareResults || null
        }

        setConversations(prev =>
            prev.map(conv =>
                conv.id === activeConversationId
                    ? { ...conv, messages: [...conv.messages, newMessage] }
                    : conv
            )
        )
    }

    const updateLastMessage = (content, extraData = null) => {
        setConversations(prev =>
            prev.map(conv =>
                conv.id === activeConversationId
                    ? {
                        ...conv,
                        messages: conv.messages.map((msg, index) =>
                            index === conv.messages.length - 1
                                ? {
                                    ...msg,
                                    content,
                                    timestamp: new Date(), 
                                    // 如果有新的检索信息，更新它们
                                    entities: extraData?.entities || msg.entities || [],
                                    hyperedges: extraData?.hyperedges || msg.hyperedges || [],
                                    text_units: extraData?.text_units || msg.text_units || [],
                                    // 更新对比结果
                                    isCompare: extraData?.isCompare !== undefined ? extraData.isCompare : msg.isCompare,
                                    compareResults: extraData?.compareResults || msg.compareResults
                                }
                                : msg
                        )
                    }
                    : conv
            )
        )
    }

    const readStream = async (reader, onChunk) => {
        const decoder = new TextDecoder()
        let buffer = ''

        // eslint-disable-next-line no-constant-condition
        while (true) {
            const { done, value } = await reader.read()
            if (done) break

            buffer += decoder.decode(value, { stream: true })

            const lines = buffer.split('\n')

            buffer = lines.pop() || ''

            for (const line of lines) {
                if (line.trim()) {
                    try {
                        const data = JSON.parse(line)
                        try {
                            onChunk(data)
                        } catch (handlerError) {
                            console.error('Stream handler error:', handlerError)
                        }
                    } catch (e) {
                        console.error('JSON parse error:', e)
                    }
                }
            }
        }
        if (buffer.trim()) {
            try {
                const data = JSON.parse(buffer)
                onChunk(data)
            } catch (e) { console.error('Final JSON parse error:', e) }
        }
    }

    // 单模式查询函数
    const querySingleMode = async (question, mode) => {
        const response = await fetch(`${SERVER_URL}/hyperrag/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                question: question,
                mode: mode,
                top_k: 60,
                max_token_for_text_unit: 12000,
                max_token_for_entity_context: 300,
                max_token_for_relation_context: 1600,
                only_need_context: false,
                response_type: 'Multiple Paragraphs',
                database: storeGlobalUser.selectedDatabase
            }),
        })
        console.log('response:', response)
        if (!response.ok) {
            throw new Error(`网络错误: ${response.status}`)
        }

        const reader = response.body.getReader()
        let accumulatedResponse = ""
        let graphData = {} // 用来存图谱数据

        await readStream(reader, (data) => {

            if (data.type === 'data') {
                console.log('收到图谱数据:', data.data)
                graphData = data.data

                updateLastMessage('', {
                    entities: graphData.entities || [],
                    hyperedges: graphData.hyperedges || [],
                    text_units: graphData.text_units || [],
                    isCompare: false
                })
            }
            else if (data.type === 'chunk') {
                const chunk = data.content || ""
                accumulatedResponse += chunk

                updateLastMessage(accumulatedResponse, {
                    entities: graphData.entities || [],
                    hyperedges: graphData.hyperedges || [],
                    text_units: graphData.text_units || [],
                    isCompare: false
                })
            }
        })

        return {
            success: true,
            response: accumulatedResponse,
            ...graphData
        }
    }

    const queryFastMode = async (question) => {
        const response = await fetch(`${SERVER_URL}/process_message_stream`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: question
            }),
        })

        if (!response.ok) {
            throw new Error(`网络错误: ${response.status}`)
        }

        const reader = response.body.getReader()
        let accumulatedResponse = ""

        await readStream(reader, (data) => {
            if (data.type === 'chunk') {
                const chunk = data.content || ""
                accumulatedResponse += chunk
                updateLastMessage(accumulatedResponse, {
                    entities: [],
                    hyperedges: [],
                    text_units: []
                })
            } else if (data.type === 'error') {
                throw new Error(data.message || '请求失败')
            }
        })

        return {
            success: true,
            response: accumulatedResponse
        }
    }

    const handleSubmit = async () => {
        if (!inputValue.trim() || isLoading) {
            return
        }

        const userMessage = inputValue.trim()
        const composedMessage = buildPrompt(userMessage)
        const isFastMode = answerMode === 'fast'
        const responseRole = isFastMode ? 'llm' : 'robust-hyper'
        setInputValue('')
        setIsLoading(true)

        // Add user message
        addMessage(userMessage, 'user')

        addMessage(isFastMode ? '正在快速生成...' : '正在思考中...', responseRole)

        try {
            if (isFastMode) {
                const data = await queryFastMode(composedMessage)

                if (data.success) {
                    updateLastMessage(data.response || '暂无返回内容', {
                        entities: [],
                        hyperedges: [],
                        text_units: []
                    })
                } else {
                    throw new Error(data.message || '请求失败')
                }
            } else {
                const data = await querySingleMode(composedMessage, 'robust-hyper')

                if (data.success) {
                    const responseContent = data.response || '暂无返回内容'

                    updateLastMessage(responseContent, {
                        entities: data.entities || [],
                        hyperedges: data.hyperedges || [],
                        text_units: data.text_units || []
                    })
                } else {
                    throw new Error(data.message || '请求失败')
                }
            }
        } catch (error) {
            console.error('Error sending message:', error)
            updateLastMessage(`出错了：${error instanceof Error ? error.message : '未知错误'}`)
        }

        setIsLoading(false)
    }

    const handleKeyPress = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            handleSubmit()
        }
    }

    // Effects
    useEffect(() => {
        storeGlobalUser.restoreSelectedDatabase()
        storeGlobalUser.loadDatabases()
        loadFromStorage()
    }, [])

    useEffect(() => {
        const lastError = sessionStorage.getItem('hyperrag_last_error')
        if (lastError) {
            console.error('Recovered last error before reload:', lastError)
            sessionStorage.removeItem('hyperrag_last_error')
        }

        const handleError = (event) => {
            const message = event?.error?.stack || event?.message || 'Unknown error'
            sessionStorage.setItem('hyperrag_last_error', message)
        }

        const handleRejection = (event) => {
            const message = event?.reason?.stack || event?.reason || 'Unhandled rejection'
            sessionStorage.setItem('hyperrag_last_error', String(message))
        }

        window.addEventListener('error', handleError)
        window.addEventListener('unhandledrejection', handleRejection)

        return () => {
            window.removeEventListener('error', handleError)
            window.removeEventListener('unhandledrejection', handleRejection)
        }
    }, [])

    useEffect(() => {
        if (conversations.length > 0) {
            saveToStorage()
        }
    }, [conversations, activeConversationId])

    useEffect(() => {
        if (messagesEndRef.current) {
            messagesEndRef.current.scrollIntoView({
                behavior: 'smooth',
                block: 'nearest',
                inline: 'nearest'
            })
        }
    }, [activeConversation?.messages, isLoading])

    return (
        <div className="flex bg-gradient-to-br from-slate-950 via-slate-950 to-blue-950 text-slate-100">
            {/* Sidebar */}
            <div className="w-56 bg-slate-900/90 border-r border-slate-800/80 shadow-[inset_-1px_0_0_rgba(30,41,59,0.6)] flex flex-col">

                {/* Mode Selector */}
            
                
                {/* Header */}
                <Separator className="my-3 bg-slate-800/80" />
                <div className="p-4 border-b border-slate-800/80">
                    <Button
                        onClick={createNewConversation}
                        className="w-full border border-blue-500/70 !bg-blue-900/30 !text-blue-100 hover:!bg-blue-800/40"
                        variant="outline"
                    >
                        <Plus className="w-4 h-4 mr-2" />
                        开启新对话
                    </Button>
                </div>

                {/* Conversations List */}
                <ScrollArea className="flex-1 p-2">
                    <div className="space-y-2">
                        {conversations.map((conv) => (
                            <div
                                key={conv.id}
                                className={`group p-1 rounded-lg cursor-pointer transition-colors border ${activeConversationId === conv.id
                                    ? 'bg-blue-900/40 border-blue-700/60'
                                    : 'border-transparent hover:bg-slate-800/60'
                                    }`}
                                onClick={() => setActiveConversationId(conv.id)}
                            >
                                <div className="flex items-center justify-between">
                                    <div className="flex items-center space-x-2 flex-1 min-w-0">
                                        <MessageCircle className="w-4 h-4 text-slate-400" />
                                        <span className="text-sm font-medium text-slate-100 truncate">
                                            {conv.title}
                                        </span>
                                    </div>
                                    <Button
                                        variant="ghost"
                                        size="icon"
                                        className="opacity-0 group-hover:opacity-100 h-6 w-6"
                                        onClick={(e) => {
                                            e.stopPropagation()
                                            deleteConversation(conv.id)
                                        }}
                                    >
                                        <Trash2 className="w-3 h-3" />
                                    </Button>
                                </div>

                            </div>
                        ))}
                    </div>
                </ScrollArea>

                {/* Controls */}
                <div className="p-4 border-t border-slate-800/80 space-y-4">
                    <Button
                        variant="outline"
                        onClick={clearAllChats}
                        className="w-full border border-slate-600 !bg-slate-800/40 !text-slate-100 hover:!bg-slate-700/50"
                    >
                        <RotateCcw className="w-4 h-4 mr-2" />
                        删除所有对话
                    </Button>
                </div>

            </div>

            {/* Main Content */}
            <div className="flex-1 flex flex-col">
                {/* Top Bar */}
                {/* <div className="bg-white border-b border-gray-200 p-4">
                    <div className="flex items-center justify-between w-full">
                        <div className="flex items-center space-x-4">
                            <Database className="w-5 h-5 text-gray-500" />
                            <span className="font-medium text-gray-700">Database:</span>
                            <DatabaseSelector
                                mode="buttons"
                                showCurrent={true}
                                showRefresh={true}
                                placeholder=""
                                style={{}}
                                size="small"
                                disabled={false}
                            />
                        </div>
                    </div>
                </div> */}

                {/* Chat Area */}
                <div className="flex-1 flex flex-col">
                    <div className="text-center text-3xl font-semibold text-blue-100 py-4 border-b border-slate-800/70 bg-slate-950/40">
                        地热大模型
                    </div>
                    {/* Messages */}
                    <ScrollArea className="p-4 pb-0 h-[calc(100vh-254px)] bg-slate-950/40">
                        {activeConversation?.messages.length === 0 ? (
                            <div className="flex-1 flex items-center justify-center mt-20">
                                <div className="text-center">
                                    <div className="mx-auto mb-4 text-slate-400">
                                        <IconImage src={AI_ICON_SRC} alt="AI" />
                                    </div>
                                    <h3 className="text-lg font-medium text-slate-100 mb-2">
                                        欢迎使用地热大模型
                                    </h3>
                                    <p className="text-slate-400 max-w-md">
                                        请询问关于您知识库的任何问题。
                                    </p>
                                </div>
                            </div>
                        ) : (
                            <div className="space-y-6 mx-auto">
                                    {activeConversation?.messages.map((message, index) => {
                                        // 判断是否是最后一条消息
                                        const isLastMessage = index === activeConversation.messages.length - 1;
                                        const showRetrieval = message.role === 'hyper';

                                        return (
                                            <div key={message.id}
                                                ref={isLastMessage ? messagesEndRef : null}
                                                className="flex space-x-4"
                                            >
                                            <Avatar className="bg-slate-900">
                                                {message.role === 'user' ? (
                                                    <AvatarFallback className="bg-slate-900">
                                                        <IconImage src={USER_ICON_SRC} alt="User" />
                                                    </AvatarFallback>
                                                ) : (
                                                    <AvatarFallback className="bg-slate-900">
                                                        {message.isCompare ? (
                                                            <GitCompare className="w-5 h-5 text-blue-300" />
                                                        ) : (
                                                            <IconImage src={AI_ICON_SRC} alt="AI" />
                                                        )}
                                                    </AvatarFallback>
                                                )}
                                            </Avatar>

                                            <div className="flex-1 space-y-2">
                                                <div className="flex items-center space-x-2">
                                                    <span className="font-medium text-slate-100">
                                                        {message.isCompare ? '对比分析' : getModeLabel(message.role)}
                                                    </span>
                                                    <span className="text-xs text-slate-400">
                                                        {new Date(message.timestamp).toLocaleTimeString()}
                                                    </span>
                                                </div>

                                                {message.isCompare && message.compareResults ? (
                                                    /* 对比模式的消息展示 */
                                                    <div className="grid grid-cols-2 gap-4">
                                                        {/* 模式1结果 */}
                                                        <div className="flex flex-col bg-slate-900 border border-slate-700 rounded-lg p-4">
                                                            <div className="flex items-center space-x-2 mb-3">
                                                                <div className="flex items-center space-x-2">
                                                                    {(() => {
                                                                        const mode = allModes.find(m => m.value === message.compareResults.mode1.mode)
                                                                        const IconComponent = mode?.icon
                                                                        return IconComponent ? (
                                                                            <IconComponent className="w-4 h-4" />
                                                                        ) : (
                                                                            <IconImage src={AI_ICON_SRC} alt="AI" />
                                                                        )
                                                                    })()}
                                                                    <span className="font-medium text-slate-100">
                                                                        {message.compareResults.mode1.name}
                                                                    </span>
                                                                </div>
                                                                {!message.compareResults.mode1.success && (
                                                                    <span className="text-xs text-red-400">失败</span>
                                                                )}
                                                            </div>

                                                            <div className="flex-1 flex flex-col">
                                                                <div className="flex-1 prose prose-sm prose-invert">
                                                                    <ReactMarkdown
                                                                        remarkPlugins={[remarkGfm, remarkMath]}
                                                                        rehypePlugins={[rehypeRaw, rehypeKatex]}
                                                                        components={{
                                                                            p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                                                                            code: ({ children, className }) => (
                                                                                <code className={`${className} bg-slate-800 px-1 rounded`}>
                                                                                    {children}
                                                                                </code>
                                                                            ),
                                                                            pre: ({ children }) => (
                                                                                <pre className="bg-slate-800 p-3 rounded-md overflow-x-auto">
                                                                                    {children}
                                                                                </pre>
                                                                            ),
                                                                            table: ({ children }) => (
                                                                                <div className="overflow-x-auto my-4">
                                                                                    <table className="min-w-full divide-y divide-slate-700 border border-slate-700">
                                                                                        {children}
                                                                                    </table>
                                                                                </div>
                                                                            ),
                                                                            thead: ({ children }) => <thead className="bg-slate-800">{children}</thead>,
                                                                            th: ({ children }) => (
                                                                                <th className="px-6 py-3 text-left text-xs font-medium text-slate-300 uppercase tracking-wider border-b border-slate-700">
                                                                                    {children}
                                                                                </th>
                                                                            ),
                                                                            tbody: ({ children }) => <tbody className="bg-slate-900 divide-y divide-slate-800">{children}</tbody>,
                                                                            tr: ({ children }) => <tr>{children}</tr>,
                                                                            td: ({ children }) => (
                                                                                <td className="px-6 py-4 whitespace-pre-wrap text-sm text-slate-300 border-b border-slate-800">
                                                                                    {children}
                                                                                </td>
                                                                            ),
                                                                        }}
                                                                    >
                                                                        {sanitizeContent(message.compareResults.mode1.response)}
                                                                    </ReactMarkdown>
                                                                </div>

                                                                {message.compareResults.mode1.success && (
                                                                    <div className='overflow-auto pl-2'>
                                                                        <RetrievalInfo
                                                                            entities={message.compareResults.mode1.entities || []}
                                                                            hyperedges={message.compareResults.mode1.hyperedges || []}
                                                                            textUnits={message.compareResults.mode1.text_units || []}
                                                                            mode={message.compareResults.mode1.mode}
                                                                            className="retrieval-panel"
                                                                        />

                                                                        {/* {((message.compareResults.mode1.entities && message.compareResults.mode1.entities.length > 0) ||
                                                                        (message.compareResults.mode1.hyperedges && message.compareResults.mode1.hyperedges.length > 0)) && (
                                                                            <div className="mt-4">
                                                                                <RetrievalHyperGraph
                                                                                    entities={message.compareResults.mode1.entities || []}
                                                                                    hyperedges={message.compareResults.mode1.hyperedges || []}
                                                                                    height="300px"
                                                                                    mode={message.compareResults.mode1.mode}
                                                                                    graphId={`compare-graph-1-${message.id}`}
                                                                                />
                                                                            </div>
                                                                        )} */}
                                                                    </div>
                                                                )}
                                                            </div>
                                                        </div>

                                                        {/* 模式2结果 */}
                                                        <div className="flex flex-col bg-slate-900 border border-slate-700 rounded-lg p-4">
                                                            <div className="flex items-center space-x-2 mb-3">
                                                                <div className="flex items-center space-x-2">
                                                                    {(() => {
                                                                        const mode = allModes.find(m => m.value === message.compareResults.mode2.mode)
                                                                        const IconComponent = mode?.icon
                                                                        return IconComponent ? (
                                                                            <IconComponent className="w-4 h-4" />
                                                                        ) : (
                                                                            <IconImage src={AI_ICON_SRC} alt="AI" />
                                                                        )
                                                                    })()}
                                                                    <span className="font-medium text-slate-100">
                                                                        {message.compareResults.mode2.name}
                                                                    </span>
                                                                </div>
                                                                {!message.compareResults.mode2.success && (
                                                                    <span className="text-xs text-red-400">失败</span>
                                                                )}
                                                            </div>

                                                            <div className="flex-1 flex flex-col">
                                                                <div className="flex-1 prose prose-sm prose-invert">
                                                                    <ReactMarkdown
                                                                        remarkPlugins={[remarkGfm, remarkMath]}
                                                                        rehypePlugins={[rehypeRaw, rehypeKatex]}
                                                                        components={{
                                                                            p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                                                                            code: ({ children, className }) => (
                                                                                <code className={`${className} bg-slate-800 px-1 rounded`}>
                                                                                    {children}
                                                                                </code>
                                                                            ),
                                                                            pre: ({ children }) => (
                                                                                <pre className="bg-slate-800 p-3 rounded-md overflow-x-auto">
                                                                                    {children}
                                                                                </pre>
                                                                            ),
                                                                            table: ({ children }) => (
                                                                                <div className="overflow-x-auto my-4">
                                                                                    <table className="min-w-full divide-y divide-slate-700 border border-slate-700">
                                                                                        {children}
                                                                                    </table>
                                                                                </div>
                                                                            ),
                                                                            thead: ({ children }) => <thead className="bg-slate-800">{children}</thead>,
                                                                            th: ({ children }) => (
                                                                                <th className="px-6 py-3 text-left text-xs font-medium text-slate-300 uppercase tracking-wider border-b border-slate-700">
                                                                                    {children}
                                                                                </th>
                                                                            ),
                                                                            tbody: ({ children }) => <tbody className="bg-slate-900 divide-y divide-slate-800">{children}</tbody>,
                                                                            tr: ({ children }) => <tr>{children}</tr>,
                                                                            td: ({ children }) => (
                                                                                <td className="px-6 py-4 whitespace-pre-wrap text-sm text-slate-300 border-b border-slate-800">
                                                                                    {children}
                                                                                </td>
                                                                            ),
                                                                        }}
                                                                    >
                                                                        {sanitizeContent(message.compareResults.mode2.response)}
                                                                    </ReactMarkdown>
                                                                </div>

                                                                {message.compareResults.mode2.success && (
                                                                    <div className='overflow-auto pl-2'>
                                                                        <RetrievalInfo
                                                                            entities={message.compareResults.mode2.entities || []}
                                                                            hyperedges={message.compareResults.mode2.hyperedges || []}
                                                                            textUnits={message.compareResults.mode2.text_units || []}
                                                                            mode={message.compareResults.mode2.mode}
                                                                            className="retrieval-panel"
                                                                        />

                                                                        {/* {((message.compareResults.mode2.entities && message.compareResults.mode2.entities.length > 0) ||
                                                                        (message.compareResults.mode2.hyperedges && message.compareResults.mode2.hyperedges.length > 0)) && (
                                                                            <div className="mt-4">
                                                                                <RetrievalHyperGraph
                                                                                    entities={message.compareResults.mode2.entities || []}
                                                                                    hyperedges={message.compareResults.mode2.hyperedges || []}
                                                                                    height="300px"
                                                                                    mode={message.compareResults.mode2.mode}
                                                                                    graphId={`compare-graph-2-${message.id}`}
                                                                                />
                                                                            </div>
                                                                        )} */}
                                                                    </div>
                                                                )}
                                                            </div>
                                                        </div>
                                                    </div>
                                                ) : (
                                                    /* 单模式的消息展示（原有逻辑） */
                                                        <div className={`rounded-lg p-4 border ${message.role === 'user'
                                                            ? 'bg-blue-950/30 border-blue-900/60'
                                                            : 'bg-slate-900/70 border-slate-700/80'
                                                            }`}>
                                                        {message.role !== 'user' ? (
                                                            showRetrieval ? (
                                                                <div className='flex'>
                                                                    <div className="flex-1 prose prose-sm prose-invert z-0">
                                                                        <ReactMarkdown
                                                                            remarkPlugins={[remarkGfm, remarkMath]}
                                                                            rehypePlugins={[rehypeRaw, rehypeKatex]}
                                                                            components={{
                                                                                p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                                                                                code: ({ children, className }) => (
                                                                                    <code className={`${className} bg-slate-800 px-1 rounded`}>
                                                                                        {children}
                                                                                    </code>
                                                                                ),
                                                                                pre: ({ children }) => (
                                                                                    <pre className="bg-slate-800 p-3 rounded-md overflow-x-auto">
                                                                                        {children}
                                                                                    </pre>
                                                                                ),
                                                                                table: ({ children }) => (
                                                                                    <div className="overflow-x-auto my-4">
                                                                                        <table className="min-w-full divide-y divide-slate-700 border border-slate-700">
                                                                                            {children}
                                                                                        </table>
                                                                                    </div>
                                                                                ),
                                                                                thead: ({ children }) => <thead className="bg-slate-800">{children}</thead>,
                                                                                th: ({ children }) => (
                                                                                    <th className="px-6 py-3 text-left text-xs font-medium text-slate-300 uppercase tracking-wider border-b border-slate-700">
                                                                                        {children}
                                                                                    </th>
                                                                                ),
                                                                                tbody: ({ children }) => <tbody className="bg-slate-900 divide-y divide-slate-800">{children}</tbody>,
                                                                                tr: ({ children }) => <tr>{children}</tr>,
                                                                                td: ({ children }) => (
                                                                                    <td className="px-6 py-4 whitespace-pre-wrap text-sm text-slate-300 border-b border-slate-800">
                                                                                        {children}
                                                                                    </td>
                                                                                ),
                                                                            }}
                                                                        >
                                                                            {sanitizeContent(message.content)}
                                                                        </ReactMarkdown>
                                                                    </div>
                                                                    <div className='flex-[0.7] overflow-auto pl-2 z-10'>
                                                                        <RetrievalInfo
                                                                            entities={message.entities || []}
                                                                            hyperedges={message.hyperedges || []}
                                                                            textUnits={message.text_units || []}
                                                                            mode={message.role}
                                                                            className="retrieval-panel"
                                                                        />

                                                                        {((message.entities && message.entities.length > 0) ||
                                                                        (message.hyperedges && message.hyperedges.length > 0)) && (
                                                                            <div className="mt-4">
                                                                                <RetrievalHyperGraph
                                                                                    entities={message.entities || []}
                                                                                    hyperedges={message.hyperedges || []}
                                                                                    height="400px"
                                                                                    mode={message.role}
                                                                                    graphId={`retrieval-graph-${message.id}`}
                                                                                />
                                                                            </div>
                                                                        )}
                                                                    </div>
                                                                </div>
                                                            ) : (
                                                                <div className="prose prose-sm prose-invert z-0">
                                                                    <ReactMarkdown
                                                                        remarkPlugins={[remarkGfm, remarkMath]}
                                                                        rehypePlugins={[rehypeRaw, rehypeKatex]}
                                                                        components={{
                                                                            p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                                                                            code: ({ children, className }) => (
                                                                                <code className={`${className} bg-slate-800 px-1 rounded`}>
                                                                                    {children}
                                                                                </code>
                                                                            ),
                                                                            pre: ({ children }) => (
                                                                                <pre className="bg-slate-800 p-3 rounded-md overflow-x-auto">
                                                                                    {children}
                                                                                </pre>
                                                                            ),
                                                                            table: ({ children }) => (
                                                                                <div className="overflow-x-auto my-4">
                                                                                    <table className="min-w-full divide-y divide-slate-700 border border-slate-700">
                                                                                        {children}
                                                                                    </table>
                                                                                </div>
                                                                            ),
                                                                            thead: ({ children }) => <thead className="bg-slate-800">{children}</thead>,
                                                                            th: ({ children }) => (
                                                                                <th className="px-6 py-3 text-left text-xs font-medium text-slate-300 uppercase tracking-wider border-b border-slate-700">
                                                                                    {children}
                                                                                </th>
                                                                            ),
                                                                            tbody: ({ children }) => <tbody className="bg-slate-900 divide-y divide-slate-800">{children}</tbody>,
                                                                            tr: ({ children }) => <tr>{children}</tr>,
                                                                            td: ({ children }) => (
                                                                                <td className="px-6 py-4 whitespace-pre-wrap text-sm text-slate-300 border-b border-slate-800">
                                                                                    {children}
                                                                                </td>
                                                                            ),
                                                                        }}
                                                                    >
                                                                        {sanitizeContent(message.content)}
                                                                    </ReactMarkdown>
                                                                </div>
                                                            )
                                                        ) : (
                                                            <p className="text-slate-100 whitespace-pre-wrap m-0">
                                                                {message.content}
                                                            </p>
                                                        )}
                                                    </div>
                                                )}
                                            </div>
                                        </div>
                                    )
                                })}
                            </div>
                        )}
                    </ScrollArea>

                    {/* Input Area */}
                    <div className="border-t border-slate-800/80 bg-slate-900/70 p-2 pb-10">
                        <div className="max-w-4xl mx-auto space-y-2">
                            <div className="flex flex-wrap items-center gap-2">
                                <div className="flex items-center gap-2">
                                    <Button
                                        type="button"
                                        size="sm"
                                        variant={answerMode === 'think' ? 'default' : 'outline'}
                                        className={answerMode === 'think' ? 'border border-blue-500 !bg-blue-900/40 !text-blue-100' : 'border border-slate-600 !bg-slate-800/40 !text-slate-100'}
                                        onClick={() => setAnswerMode('think')}
                                    >
                                        思考模式
                                    </Button>
                                    <Button
                                        type="button"
                                        size="sm"
                                        variant={answerMode === 'fast' ? 'default' : 'outline'}
                                        className={answerMode === 'fast' ? 'border border-blue-500 !bg-blue-900/40 !text-blue-100' : 'border border-slate-600 !bg-slate-800/40 !text-slate-100'}
                                        onClick={() => setAnswerMode('fast')}
                                    >
                                        快速模式
                                    </Button>
                                </div>

                                <div className="flex flex-wrap gap-2">
                                    {promptActions.map(action => {
                                        const isActive = activePromptActions.includes(action.id)
                                        return (
                                            <Button
                                                key={action.id}
                                                type="button"
                                                size="sm"
                                                variant={isActive ? 'default' : 'outline'}
                                                className={isActive ? 'border border-blue-500 !bg-blue-900/40 !text-blue-100' : 'border border-slate-600 !bg-slate-800/40 !text-slate-100'}
                                                onClick={() => togglePromptAction(action.id)}
                                            >
                                                {action.label}
                                            </Button>
                                        )
                                    })}
                                </div>

                                <Button
                                    type="button"
                                    size="sm"
                                    variant="outline"
                                    className="border border-slate-600 !bg-slate-800/40 !text-slate-100"
                                    onClick={() => {}}
                                    title="暂未开放"
                                >
                                    <Paperclip className="w-4 h-4 mr-1" />
                                    上传附件
                                </Button>
                            </div>

                            <div className="flex space-x-4 items-center">
                                <Textarea
                                    value={inputValue}
                                    onChange={(e) => setInputValue(e.target.value)}
                                    onKeyPress={handleKeyPress}
                                    placeholder={answerMode === 'fast' ? '快速提问...' : '提出您的问题...'}
                                    className="flex-1 h-7 resize-none !bg-slate-900 !text-slate-100 !placeholder:text-slate-400 border border-slate-700"
                                    disabled={isLoading}
                                />
                                <Button
                                    onClick={handleSubmit}
                                    disabled={!inputValue.trim() || isLoading}
                                    size="lg"
                                    className="px-6"
                                >
                                    {isLoading ? (
                                        <Loader2 className="w-4 h-4 animate-spin" />
                                    ) : (
                                        <Send className="w-4 h-4" />
                                    )}
                                </Button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    )
}

export default observer(HyperRAGHome)
