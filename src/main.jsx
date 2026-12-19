import React, { useState, useEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  ArrowUp,
  Bookmark,
  ChartNoAxesColumn,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  History,
  MessageCircle,
  Plus,
  Radio,
  Route,
  Search,
  Sparkles,
  TrainFront,
  TrendingUp,
  X,
  Check,
  MapPin,
  RotateCcw,
  TriangleAlert,
  Trash2,
} from 'lucide-react'
import { Report } from './report.jsx'
import './style.css'

const prompts = [
  [Radio, 'Live status', 'What’s the running status of', 'status'],
  [ChartNoAxesColumn, 'Delay history', 'How often is this train late?', 'history'],
  [Route, 'Station & segment trends', 'Which stations and segments have the most delays?', 'stations'],
  [Clock3, 'Peak delay times', 'Which days and times have the longest delays?', 'time'],
  [Sparkles, 'ML delay forecast', 'Predict the expected arrival delay for this train', 'predict'],
]
const nav = [
  [MessageCircle, 'Chat'],
  [Bookmark, 'Saved trains'],
  [History, 'History'],
]

function useStored(key) {
  const [value, setValue] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(key)) || []
    } catch {
      return []
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value))
    } catch {
      /* Session-only fallback */
    }
  }, [value, key])
  return [value, setValue]
}

function Modal({ title, close, children }) {
  const ref = useRef(null)
  useEffect(() => {
    const dialog = ref.current
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => e.target === ref.current && close()}
      aria-label={title}
    >
      <div className="modal-body">
        <div className="section-title">
          <h2>{title}</h2>
          <button className="icon" onClick={close} aria-label="Close">
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}

function TrainList({ trains, select }) {
  const [filter, setFilter] = useState('')
  const rows = trains.filter((t) =>
    [t.name, t.number, t.from, t.to].join(' ').toLowerCase().includes(filter.toLowerCase().trim()),
  )
  return (
    <>
      <label className="filter">
        <Search />
        <input
          aria-label="Filter trains"
          placeholder="Search by name, number, or station"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
      </label>
      <div className="train-list">
        {rows.map((t) => (
          <button key={t.number} onClick={() => select(t)}>
            <TrainFront />
            <span>
              <strong>
                {t.number} · {t.name}
              </strong>
              <small>
                {t.from} → {t.to}
              </small>
            </span>
            <ChevronRight />
          </button>
        ))}
        {!rows.length && <p>No matches in this list. Try another name or number.</p>}
      </div>
    </>
  )
}

function Card({ train, ask, bookmark }) {
  const { number, name, from, to, delay } = train
  return (
    <article className="train-card">
      <button className="open-train" onClick={() => ask(train)}>
        <span className="number">
          <TrainFront />
          {number}
        </span>
        <strong>{name}</strong>
        <span className="route">
          {from} <ArrowRight /> {to}
        </span>
        {delay != null && (
          <span className={'badge ' + (delay > 0 ? 'late' : '')}>
            <i />
            {delay > 0 ? delay + ' min late' : 'On time'}
          </span>
        )}
      </button>
      {bookmark(train)}
    </article>
  )
}

function App({ demo, trains, metrics }) {
  const [saved, setSaved] = useStored('rd-saved-' + demo)
  const [history, setHistory] = useStored('rd-history-' + demo)
  const [page, setPage] = useState('Chat')
  const [dialog, setDialog] = useState(null)
  const [draft, setDraft] = useState('')
  const [thread, setThread] = useState([])
  const [pending, setPending] = useState(false)
  const [notice, setNotice] = useState('')
  const input = useRef(null)
  const last = useRef(null)
  const timer = useRef(null)
  const request = useRef(null)
  const activeTrain = thread.findLast((row) => row.reply?.train)?.reply.train
  const previous = thread.at(-1)?.reply
  const chat = page === 'Chat' && thread.length > 0
  const home = page === 'Chat' && !chat
  function go(next) {
    setPage(next)
    window.scrollTo(0, 0)
  }
  function reset() {
    request.current?.abort()
    setThread([])
    setPending(false)
    setDraft('')
    setDialog(null)
    go('Chat')
  }
  function toast(text) {
    setNotice(text)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setNotice(''), 2000)
  }

  function bookmark(train) {
    const on = saved.some((t) => t.number === train.number)
    const title = (on ? 'Unsave ' : 'Save ') + train.name
    return (
      <button
        className={'icon save ' + (on ? 'on' : '')}
        title={title}
        aria-label={title}
        aria-pressed={on}
        onClick={() => {
          setSaved(on ? saved.filter((t) => t.number !== train.number) : [train, ...saved])
          toast(on ? 'Removed from saved trains' : 'Train saved')
        }}
      >
        <Bookmark fill={on ? 'currentColor' : 'none'} />
      </button>
    )
  }

  async function submit(message, options = {}) {
    if (!message.trim() || pending) return
    const fresh = options.fresh
    const waiting = !fresh && previous?.choices
    const topic =
      options.topic ||
      (waiting && !/status|delay|time|station|often|recent|average/i.test(message)
        ? previous.intent
        : undefined)
    const query = {
      message: message.trim(),
      context: fresh ? undefined : activeTrain?.number,
      topic,
      selected: options.selected,
    }
    setDraft('')
    setPage('Chat')
    setPending(true)
    setDialog(null)
    const rows = fresh ? [] : thread
    setThread([...rows, { message }])
    const controller = new AbortController()
    request.current = controller
    let reply
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(query),
        signal: controller.signal,
      })
      reply = await response.json()
      if (!response.ok && !reply.text) {
        reply = { text: reply.error || 'Please check your question and try again.', retry: false }
      } else if (!reply.text) {
        throw Error()
      }
    } catch {
      reply = { text: 'I couldn’t connect. Check your connection and try again.', retry: true }
    }
    if (controller.signal.aborted) return
    setPending(false)
    setThread([...rows, { message, reply, query }])
    if (reply.train) {
      const entry = { message, train: reply.train, time: Date.now(), topic: reply.intent }
      setHistory([entry, ...history].slice(0, 40))
    }
  }

  useEffect(() => {
    if (chat) last.current?.scrollIntoView({ block: 'start' })
  }, [thread, chat])

  const choose = (train, index) => {
    const prompt = prompts[index ?? 0]
    submit(
      index == null
        ? train.number + ' · ' + train.name
        : index === 0
          ? prompt[2] + ' ' + train.number + '?'
          : train.number + ' · ' + prompt[2],
      { fresh: true, topic: prompt[3], selected: train.number },
    )
  }
  const composer = (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault()
        if (!draft.trim()) input.current.focus()
        else submit(draft)
      }}
    >
      <Sparkles className="magic" />
      <input
        ref={input}
        maxLength={400}
        aria-label="Ask RailDisha"
        autoComplete="off"
        placeholder={chat ? 'Ask a follow-up…' : 'Ask by train name or number…'}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
      />
      <button className="send" disabled={pending} aria-label="Send question">
        <ArrowUp />
      </button>
    </form>
  )

  const suggestions = (
    <div className="prompts">
      {prompts.map(([Icon, label, question, topic], i) => (
        <button
          key={label}
          disabled={pending}
          onClick={() => {
            if (chat && activeTrain)
              submit(i === 0 ? question + ' ' + activeTrain.number + '?' : question, {
                topic,
                selected: activeTrain.number,
              })
            else if (draft.trim())
              submit((i === 0 ? question + ' ' + draft + '?' : draft + ' · ' + question).slice(0, 400), {
                topic,
              })
            else setDialog(i)
          }}
        >
          <Icon />
          {label}
        </button>
      ))}
    </div>
  )

  const cards = (items) => (
    <div className="cards">
      {items.map((t) => (
        <Card train={t} key={t.number} ask={(t) => choose(t)} bookmark={bookmark} />
      ))}
    </div>
  )
  return (
    <>
      <header>
        <div className="bar">
          <button className="brand" onClick={reset}>
            <img src="/logo.svg" alt="" />
            <span>
              RailDisha <b>AI</b>
            </span>
          </button>
          <nav>
            {nav.map(([Icon, label]) => (
              <button
                key={label}
                onClick={() => go(label)}
                aria-current={page === label ? 'page' : undefined}
              >
                <Icon />
                {label}
              </button>
            ))}
          </nav>
          <div className="tools">
            <button
              className={'mode ' + (!demo ? 'connected' : '')}
              onClick={() => setDialog('Data source')}
            >
              <i />
              {demo ? 'Kaggle 2025–26' : 'RailRadar + Kaggle'} <ChevronDown />
            </button>
            <button
              className="icon help"
              title="Help"
              aria-label="Help"
              onClick={() => setDialog('Using RailDisha')}
            >
              <CircleHelp />
            </button>
          </div>
        </div>
      </header>

      {home && (
        <main className="home">
          <img
            className="hero"
            src="/train.png"
            alt="A Vande Bharat train travelling through the hills"
          />
          <h1>How’s your train running?</h1>
          <p className="subtitle">
            Check live status, recent delays, and station-wise trends in one chat.
          </p>
          {composer}
          {suggestions}
          <section className="popular">
            <div className="section-title">
              <h2>
                <TrendingUp />
                Popular trains
              </h2>
              <button className="link" onClick={() => setDialog('All trains')}>
                View all <ArrowRight />
              </button>
            </div>
            {cards(trains.slice(0, 3))}
          </section>
        </main>
      )}

      {chat && (
        <main className="chat">
          <div className="section-title chat-title">
            <h2>
              <MessageCircle />
              Train assistant
            </h2>
            <button className="link" onClick={reset}>
              <Plus />
              New chat
            </button>
          </div>
          {thread.map(({ message, reply, query }, i) => (
            <section className="turn" key={i} ref={i === thread.length - 1 ? last : null}>
              <div className="bubble">{message}</div>
              <div className="reply" aria-live="polite">
                <div className="bot">
                  <Sparkles />
                  RailDisha AI
                </div>
                {!reply ? (
                  <p>Checking train records…</p>
                ) : reply.train ? (
                  <Report data={reply} bookmark={bookmark} />
                ) : (
                  <>
                    <p>{reply.text}</p>
                    {reply.retry && (
                      <button className="link" onClick={() => submit(message, query)} disabled={pending}>
                        <RotateCcw />
                        Retry
                      </button>
                    )}
                    <div className="choices">
                      {reply.choices?.map((t) => (
                        <button
                          key={t.number}
                          disabled={pending}
                          onClick={() =>
                            submit(
                              t.number +
                                ' · ' +
                                t.name +
                                (reply.limit < 10 ? ' · last ' + reply.limit + ' trips' : ''),
                              { topic: reply.intent === 'unsupported' ? 'status' : reply.intent, selected: t.number },
                            )
                          }
                        >
                          {t.number} · {t.name}
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </div>
            </section>
          ))}
          <div className="dock">
            {suggestions}
            {composer}
          </div>
        </main>
      )}

      {page !== 'Chat' && (
        <main className="library">
          <div className="section-title">
            <h2>{page}</h2>
            {page === 'History' && history.length > 0 && (
              <button className="link" onClick={() => setDialog('Clear history?')}>
                <Trash2 />
                Clear history
              </button>
            )}
          </div>
          {page === 'Saved trains' && saved.length ? (
            cards(saved)
          ) : page === 'History' && history.length ? (
            <div className="train-list history">
              {history.map((entry) => (
                <button
                  key={entry.time}
                  onClick={() =>
                    submit(entry.message, {
                      fresh: true,
                      topic: entry.topic,
                      selected: entry.train.number,
                    })
                  }
                >
                  <History />
                  <span>
                    <strong>{entry.message}</strong>
                    <small>
                      {entry.train.number} · {entry.train.name} ·{' '}
                      {new Date(entry.time).toLocaleString('en-IN')}
                    </small>
                  </span>
                  <ChevronRight />
                </button>
              ))}
            </div>
          ) : (
            <div className="empty">
              {page === 'History' ? <History /> : <Bookmark />}
              <h3>{page === 'History' ? 'No recent questions' : 'No saved trains yet'}</h3>
              <p>
                {page === 'History'
                  ? 'Your train questions will appear here on this device.'
                  : 'Use the bookmark on a train to find it here later.'}
              </p>
              <button className="primary" onClick={reset}>
                Start a chat
              </button>
            </div>
          )}
        </main>
      )}
      {!chat && (
        <footer>
          <i />
          {demo
            ? 'Kaggle Indian Railways delay dataset (Feb 2025 – Feb 2026) · Configure RAILRADAR_API_KEY for live status'
            : 'RailRadar live status + Kaggle historical dataset · Confirm travel details with Indian Railways'}
        </footer>
      )}

      {dialog !== null && (
        <Modal
          title={typeof dialog === 'number' ? prompts[dialog][1] : dialog}
          close={() => setDialog(null)}
        >
          {typeof dialog === 'number' || dialog === 'All trains' ? (
            <>
              <p>
                Choose a train to check
                {typeof dialog === 'number'
                  ? ' ' + prompts[dialog][1].toLowerCase()
                  : ' its status and delay history'}
                .
              </p>
              <TrainList
                trains={trains}
                select={(t) => choose(t, typeof dialog === 'number' ? dialog : undefined)}
              />
            </>
          ) : dialog === 'Clear history?' ? (
            <>
              <p>This removes your recent questions from this device. Your saved trains will stay.</p>
              <button
                className="primary"
                onClick={() => {
                  setHistory([])
                  setDialog(null)
                }}
              >
                Clear history
              </button>
            </>
          ) : (
            <>
              {dialog === 'Using RailDisha' && (
                <>
                  <h3>Ask about a train</h3>
                  <p>
                    Try “Is 22436 running late?” or “How often is Mumbai Rajdhani delayed?” Then ask
                    “Which stations are worst?” in the same chat.
                  </p>
                  <h3>Reading the numbers</h3>
                  <p>
                    Any arrival after schedule counts as late. The average includes on-time and early
                    arrivals as zero minutes. Day comparisons use departure dates. Time windows use
                    scheduled station arrivals in IST.
                  </p>
                </>
              )}
              <h3>{demo ? 'Kaggle Historical Dataset' : 'RailRadar + Kaggle'}</h3>
              <p>
                {demo
                  ? 'Historical delay analytics and LightGBM models run on the real Indian Railways Delay Dataset (Feb 2025 – Feb 2026, 8,720 trains). To add live running status, configure RAILRADAR_API_KEY on the server and restart.'
                  : 'Live running status comes from RailRadar. Historical analytics and ML forecasts combine persisted RailRadar observations with the Kaggle Indian Railways dataset (Feb 2025 – Feb 2026). Confirm your journey with Indian Railways.'}
              </p>
              <p>
                Saved trains and recent questions stay in this browser.
                {!demo && ' Train searches are sent to RailRadar. Enter train details only.'}
              </p>
              {metrics?.delay_models && (
                <>
                  <h3>ML &amp; NLP models</h3>
                  <p>
                    Delay regressor MAE: {metrics.delay_models.regression?.mae_minutes} min · Risk
                    classifier ROC-AUC: {metrics.delay_models.classification?.roc_auc} · Intent NLP
                    5-fold accuracy: {Math.round((metrics.intent_model?.cv_accuracy || 0) * 100)}%
                  </p>
                </>
              )}
            </>
          )}
        </Modal>
      )}
      {notice && (
        <div className="toast" role="status">
          <Check />
          {notice}
        </div>
      )}
    </>
  )
}

const root = createRoot(document.getElementById('root'))
fetch('/api/config')
  .then((r) => r.json())
  .then((config) => root.render(<App {...config} />))
  .catch(() =>
    root.render(
      <div className="empty">
        <TriangleAlert />
        <p>Couldn’t load RailDisha.</p>
        <button className="primary" onClick={() => location.reload()}>
          Try again
        </button>
      </div>,
    ),
  )
