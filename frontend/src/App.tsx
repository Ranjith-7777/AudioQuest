import { useEffect, useMemo, useRef, useState } from 'react'
import { api, audioUrl, type AudioRecord, type Graph, type Job, type Readiness, type SearchResponse, type SearchResult } from './api'

type View = 'search' | 'library' | 'inspector' | 'reasoning' | 'evidence' | 'lab' | 'annotation' | 'settings'

const NAV: Array<{ id: View; label: string; icon: string; group: string }> = [
  { id: 'search', label: 'Intelligent Search', icon: '⌕', group: 'Explore' },
  { id: 'library', label: 'Audio Library', icon: '▤', group: 'Explore' },
  { id: 'inspector', label: 'Audio Inspector', icon: '≋', group: 'Inspect' },
  { id: 'reasoning', label: 'Reasoning Explorer', icon: '⌘', group: 'Inspect' },
  { id: 'evidence', label: 'Evidence Explorer', icon: '◇', group: 'Inspect' },
  { id: 'lab', label: 'Research Lab', icon: '△', group: 'Research' },
  { id: 'annotation', label: 'Annotation Studio', icon: '✎', group: 'Research' },
  { id: 'settings', label: 'System Status', icon: '⚙', group: 'System' },
]

const EXAMPLES = [
  'Find a dog barking before a cat meows',
  'Find running water overlapping speech',
  'Find a vacuum cleaner without human speech',
]

function formatDuration(seconds: number | null) {
  if (!seconds) return '—'
  const minutes = Math.floor(seconds / 60)
  return `${String(minutes).padStart(2, '0')}:${String(Math.round(seconds % 60)).padStart(2, '0')}`
}

function Waveform({ src, accent = '#69d9e7' }: { src: string; accent?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let cancelled = false
    const draw = async () => {
      try {
        const buffer = await (await fetch(src)).arrayBuffer()
        const context = new AudioContext()
        const decoded = await context.decodeAudioData(buffer)
        if (cancelled) return
        const data = decoded.getChannelData(0)
        const canvas = canvasRef.current
        if (!canvas) return
        const ratio = window.devicePixelRatio || 1
        canvas.width = canvas.clientWidth * ratio
        canvas.height = canvas.clientHeight * ratio
        const pen = canvas.getContext('2d')!
        pen.scale(ratio, ratio)
        pen.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight)
        pen.strokeStyle = accent
        pen.globalAlpha = 0.85
        pen.lineWidth = 1.2
        pen.beginPath()
        const step = Math.max(1, Math.floor(data.length / canvas.clientWidth))
        for (let x = 0; x < canvas.clientWidth; x += 1) {
          const start = x * step
          let peak = 0
          for (let j = start; j < Math.min(start + step, data.length); j += 1) peak = Math.max(peak, Math.abs(data[j]))
          const y = canvas.clientHeight / 2
          const amplitude = Math.max(2, peak * canvas.clientHeight * 0.42)
          pen.moveTo(x, y - amplitude)
          pen.lineTo(x, y + amplitude)
        }
        pen.stroke()
        await context.close()
      } catch {
        setFailed(true)
      }
    }
    void draw()
    return () => { cancelled = true }
  }, [src, accent])
  return <div className="waveform-shell"><canvas ref={canvasRef} aria-label="Audio waveform" />{failed && <span className="waveform-fallback">waveform unavailable</span>}</div>
}

function MiniWave({ accent = '#69d9e7' }: { accent?: string }) {
  return <svg className="mini-wave" viewBox="0 0 240 48" role="img" aria-label="Waveform preview"><path d="M0 25h8l6-8 6 16 7-22 7 28 9-14 9 3 10-13 8 18 8-8 10 2 10-12 8 21 9-28 8 25 10-12 8 8 10-14 9 12 9-20 8 27 9-14 8 6 8-4 9 10 9-17 8 9 9 2 10-19 8 25 8-14 9 8 9-5 8 11 8-15 10 5 8 0 8-8 10 17 9-7 8 3 9-13 8 19 8-8 9 0 9 5 8-11 8 9 10-4 8 0 9 3 9-5 10 1" fill="none" stroke={accent} strokeWidth="2" strokeLinecap="round" /></svg>
}

function GraphTimeline({ graph }: { graph: Graph | null }) {
  if (!graph) return <div className="empty-state compact">No predicted event graph yet. Start indexing this recording.</div>
  return <div className="graph-timeline">
    <div className="graph-axis"><span>0s</span><span>{formatDuration(graph.duration_seconds)}</span></div>
    <div className="graph-track">
      {graph.nodes.map((node) => <div key={node.event_id} className="event-chip" style={{ left: `${(node.start_seconds / graph.duration_seconds) * 100}%`, width: `${Math.max(1.2, ((node.end_seconds - node.start_seconds) / graph.duration_seconds) * 100)}%` }} title={`${node.event_class} ${node.start_seconds.toFixed(2)}–${node.end_seconds.toFixed(2)}s`}><span>{node.event_class.replaceAll('_', ' ')}</span></div>)}
    </div>
    <div className="graph-footnote">Point events from frame_mn10 · uncalibrated detector evidence</div>
  </div>
}

function App() {
  const [view, setView] = useState<View>('search')
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<SearchResponse | null>(null)
  const [audio, setAudio] = useState<AudioRecord[]>([])
  const [selected, setSelected] = useState<AudioRecord | null>(null)
  const [graph, setGraph] = useState<Graph | null>(null)
  const [readiness, setReadiness] = useState<Readiness | null>(null)
  const [health, setHealth] = useState<Record<string, unknown> | null>(null)
  const [notice, setNotice] = useState('')
  const [loading, setLoading] = useState(false)
  const [indexing, setIndexing] = useState<Job | null>(null)
  const grouped = useMemo(() => NAV.reduce<Record<string, typeof NAV>>((acc, item) => { (acc[item.group] ??= []).push(item); return acc }, {}), [])

  const refresh = async () => {
    try {
      const [library, readinessData, healthData] = await Promise.all([api.listAudio(), api.readiness(), api.health()])
      setAudio(library.items)
      setReadiness(readinessData)
      setHealth(healthData)
      if (selected) setSelected(library.items.find((item) => item.id === selected.id) ?? selected)
    } catch (error) { setNotice(error instanceof Error ? error.message : 'Unable to reach the local API') }
  }

  useEffect(() => { void refresh() }, [])

  const selectAudio = async (record: AudioRecord, target: View = 'inspector') => {
    setSelected(record)
    setView(target)
    setGraph(null)
    try { setGraph(await api.graph(record.id)) } catch { /* graph is optional until indexing finishes */ }
  }

  const runSearch = async () => {
    if (!query.trim()) return
    setLoading(true)
    setNotice('')
    try { setResults(await api.search(query.trim())); setView('search') } catch (error) { setNotice(error instanceof Error ? error.message : 'Search failed') } finally { setLoading(false) }
  }

  const upload = async (file: File) => {
    setNotice('Uploading and hashing audio…')
    try {
      const record = await api.upload(file)
      const job = await api.createIndex(record.id)
      setIndexing(job)
      await api.runJob(job.id)
      setNotice('Audio uploaded. Indexing is running locally.')
      await refresh()
      await selectAudio(record)
      const poll = async () => {
        const current = await api.getJob(job.id)
        setIndexing(current)
        if (current.status === 'running' || current.status === 'queued') window.setTimeout(() => void poll(), 1200)
        else { await refresh(); if (current.status === 'succeeded') setNotice('Index ready. Search and inspect the recording.'); else setNotice(current.error_message ?? 'Indexing failed') }
      }
      void poll()
    } catch (error) { setNotice(error instanceof Error ? error.message : 'Upload failed') }
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><span /><span /><span /></div><div><div className="brand-name">AudioQuest</div><div className="brand-caption">audio intelligence</div></div></div>
      <button className="new-search" onClick={() => { setView('search'); setQuery('') }}><span>＋</span> New search <kbd>⌘ K</kbd></button>
      <div className="nav-groups">{Object.entries(grouped).map(([group, items]) => <section key={group} className="nav-group"><div className="nav-label">{group}</div>{items.map((item) => <button key={item.id} className={`nav-item ${view === item.id ? 'active' : ''}`} onClick={() => setView(item.id)}><span className="nav-icon">{item.icon}</span>{item.label}</button>)}</section>)}</div>
      <div className="sidebar-bottom"><div className="readiness-line"><span className={`status-dot ${readiness?.product_inference_enabled ? 'ready' : ''}`} />{readiness?.product_inference_enabled ? 'Local models ready' : 'Model setup pending'}</div><div className="provisional-note">Research benchmark provisional<br />Calibration abstention active</div></div>
    </aside>
    <main className="main-shell">
      <header className="topbar"><div className="breadcrumbs"><span>Workspace</span><span className="slash">/</span><strong>{NAV.find((item) => item.id === view)?.label}</strong></div><div className="topbar-actions"><span className="environment-pill"><span className="status-dot ready" /> Local</span><button className="avatar" aria-label="Account">RR</button></div></header>
      {notice && <div className="notice" role="status"><span>{notice}</span><button onClick={() => setNotice('')} aria-label="Dismiss">×</button></div>}
      {view === 'search' && <SearchView query={query} setQuery={setQuery} runSearch={runSearch} loading={loading} results={results} audio={audio} selected={selected} selectAudio={selectAudio} />}
      {view === 'library' && <LibraryView audio={audio} upload={upload} selectAudio={selectAudio} indexing={indexing} />}
      {view === 'inspector' && <InspectorView selected={selected} graph={graph} refresh={refresh} />}
      {view === 'reasoning' && <ReasoningView results={results} />}
      {view === 'evidence' && <EvidenceView results={results} />}
      {view === 'lab' && <LabView readiness={readiness} />}
      {view === 'annotation' && <AnnotationView />}
      {view === 'settings' && <SettingsView readiness={readiness} health={health} />}
    </main>
  </div>
}

function SearchView({ query, setQuery, runSearch, loading, results, audio, selected, selectAudio }: { query: string; setQuery: (value: string) => void; runSearch: () => void; loading: boolean; results: SearchResponse | null; audio: AudioRecord[]; selected: AudioRecord | null; selectAudio: (record: AudioRecord, target?: View) => void }) {
  return <div className="content search-page"><section className="search-hero"><div className="eyebrow">SEARCH THE LIBRARY</div><h1>Find the moment<br /><em>inside the sound.</em></h1><p>Ask for events, timing and relationships in plain language. AudioQuest keeps conventional similarity separate from calibration-gated evidence.</p><div className="search-box"><span className="search-glyph">⌕</span><input value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') runSearch() }} placeholder="Try “a dog barking before a cat meows”" aria-label="Natural language audio search" /><button onClick={runSearch} disabled={loading}>{loading ? 'Searching…' : 'Search'} <span>↗</span></button></div><div className="suggestions">{EXAMPLES.map((example) => <button key={example} onClick={() => setQuery(example)}>{example}</button>)}</div></section><section className="search-grid"><div className="results-column"><div className="section-head"><div><div className="eyebrow">{results ? `${results.results.length} RESULTS` : 'YOUR LIBRARY'}</div><h2>{results ? `Results for “${String(results.query.query_text)}”` : 'Start with a question'}</h2></div>{results && <span className="fallback-label">Similarity-only · calibration unavailable</span>}</div>{results ? <div className="result-list">{results.results.map((result) => { const record = audio.find((item) => item.id === result.audio_id); return <ResultRow key={result.audio_id} result={result} record={record} active={selected?.id === result.audio_id} onSelect={() => record && selectAudio(record)} /> })}</div> : <div className="starter-card"><MiniWave /><div><strong>Your library is ready when you are.</strong><p>Upload a recording, then search for a sound, a temporal order or a relationship.</p></div></div>}</div><aside className="search-aside"><div className="aside-card pulse-card"><div className="card-heading"><span className="live-pulse" /> LIVE QUERY UNDERSTANDING</div><div className="query-preview">{query || 'Your query will appear here'}</div><div className="operator-row"><span>PRESENT</span><span>BEFORE</span><span>OVERLAP</span></div><div className="card-note">Structured evidence stays unavailable until acoustic calibration is approved.</div></div><div className="aside-card library-card"><div className="card-heading">LIBRARY PULSE</div><div className="big-stat">{audio.length}<span>recordings</span></div><div className="small-stat"><span>Ready to inspect</span><strong>{audio.length}</strong></div><MiniWave accent="#a77aff" /></div></aside></section></div>
}

function ResultRow({ result, record, active, onSelect }: { result: SearchResult; record?: AudioRecord; active: boolean; onSelect: () => void }) {
  return <button className={`result-row ${active ? 'selected' : ''}`} onClick={onSelect}><div className="rank">{String(result.rank).padStart(2, '0')}</div><div className="result-main"><div className="result-title">{record?.original_filename ?? result.audio_id.slice(0, 12)}</div><MiniWave accent={active ? '#69d9e7' : '#5b6575'} /><div className="result-meta"><span>{formatDuration(record?.duration_seconds ?? null)}</span>{result.tags?.slice(0, 2).map((tag) => <span className="tag" key={tag}>{tag}</span>)}</div></div><div className="result-score"><span>{(result.retrieval_score * 100).toFixed(0)}%</span><small>similarity</small></div><span className="chevron">↗</span></button>
}

function LibraryView({ audio, upload, selectAudio, indexing }: { audio: AudioRecord[]; upload: (file: File) => void; selectAudio: (record: AudioRecord) => void; indexing: Job | null }) {
  const inputRef = useRef<HTMLInputElement>(null)
  return <div className="content"><section className="page-heading"><div><div className="eyebrow">AUDIO LIBRARY</div><h1>Your recordings, indexed locally.</h1><p>Uploaded files stay inside the configured backend storage root. Duplicate hashes are rejected before indexing.</p></div><button className="primary-button" onClick={() => inputRef.current?.click()}>＋ Add audio</button><input ref={inputRef} type="file" accept="audio/wav,audio/mpeg,audio/flac,audio/ogg,.wav,.mp3,.flac,.ogg" hidden onChange={(event) => { const file = event.target.files?.[0]; if (file) upload(file); event.target.value = '' }} /></section><div className="upload-panel" onClick={() => inputRef.current?.click()} onKeyDown={(event) => { if (event.key === 'Enter') inputRef.current?.click() }} role="button" tabIndex={0}><div className="upload-symbol">↑</div><div><strong>Drop audio here, or choose a file</strong><p>WAV, MP3, FLAC and OGG · local decoder support determines availability</p></div></div>{indexing && <div className="index-progress"><div><span>Indexing job</span><strong>{indexing.message ?? indexing.status}</strong></div><div className="progress-track"><div style={{ width: `${indexing.progress_percent}%` }} /></div><span>{indexing.progress_percent}%</span></div>}<div className="library-table"><div className="table-head"><span>Recording</span><span>Duration</span><span>Format</span><span>Status</span></div>{audio.length === 0 ? <div className="empty-state">No recordings yet. Add one to begin.</div> : audio.map((record) => <button key={record.id} className="library-row" onClick={() => selectAudio(record)}><span className="file-cell"><span className="file-icon">◒</span><span><strong>{record.original_filename}</strong><small>{record.sha256.slice(0, 12)}…</small></span></span><span>{formatDuration(record.duration_seconds)}</span><span>{record.extension.replace('.', '').toUpperCase()}</span><span className="status-text"><span className="status-dot ready" /> {record.status}</span></button>)}</div></div>
}

function InspectorView({ selected, graph, refresh }: { selected: AudioRecord | null; graph: Graph | null; refresh: () => void }) {
  if (!selected) return <div className="content empty-page"><div className="empty-orbit">◎</div><h1>Select a recording to inspect.</h1><p>Choose an item from the library or a search result.</p></div>
  return <div className="content inspector-page"><section className="page-heading"><div><div className="eyebrow">AUDIO INSPECTOR</div><h1>{selected.original_filename}</h1><p>{selected.sample_rate ?? '—'} Hz · {selected.channels ?? '—'} channel · {formatDuration(selected.duration_seconds)} · {selected.decoder_backend ?? 'decoder pending'}</p></div><a className="secondary-button" href={audioUrl(selected.id)} target="_blank" rel="noreferrer">Open audio ↗</a></section><div className="inspector-grid"><div className="inspector-main"><div className="audio-panel"><audio controls src={audioUrl(selected.id)} preload="metadata" /><Waveform src={audioUrl(selected.id)} /></div><div className="graph-panel"><div className="panel-head"><div><div className="eyebrow">PREDICTED EVENT GRAPH</div><h2>Temporal evidence</h2></div><span className="uncalibrated-pill">UNCALIBRATED</span></div><GraphTimeline graph={graph} /></div></div><aside className="inspector-aside"><div className="aside-card"><div className="card-heading">RECORDING DETAILS</div><dl className="detail-list"><dt>Duration</dt><dd>{formatDuration(selected.duration_seconds)}</dd><dt>Sample rate</dt><dd>{selected.sample_rate ?? '—'} Hz</dd><dt>SHA-256</dt><dd className="mono">{selected.sha256.slice(0, 16)}…</dd></dl></div><div className="aside-card"><div className="card-heading">EVIDENCE STATUS</div><div className="evidence-status"><span className="status-ring">?</span><div><strong>Calibration unavailable</strong><p>Raw detector scores are shown as evidence, never as calibrated probabilities.</p></div></div><button className="text-button" onClick={refresh}>Refresh graph ↻</button></div></aside></div></div>
}

function ReasoningView({ results }: { results: SearchResponse | null }) {
  const query = results?.query
  return <div className="content"><section className="page-heading"><div><div className="eyebrow">REASONING EXPLORER</div><h1>Trace the question.</h1><p>TCSP parses supported event entities and relations. Unresolved structure stays visible instead of being silently coerced.</p></div></section><div className="reasoning-grid"><div className="reasoning-card"><div className="card-heading">CURRENT QUERY</div><div className="large-query">{String(query?.query_text ?? 'Run a search to inspect its logical form.')}</div><div className="parse-status">{query ? String(query.parser_status ?? 'UNKNOWN') : 'WAITING'}</div></div><div className="reasoning-card"><div className="card-heading">CANONICAL LOGICAL FORM</div><pre>{query?.logical_form ? JSON.stringify(query.logical_form, null, 2) : 'No executable form yet.'}</pre></div><div className="reasoning-card full"><div className="card-heading">INTERFACE CONTRACT</div><div className="constraint-strip"><span>typed variables</span><span>strict temporal operators</span><span>shared binding</span><span>distinctness preserved</span></div><p>Reference logical forms never enter the live parser. Product graphs are predicted from uploaded audio only.</p></div></div></div>
}

function EvidenceView({ results }: { results: SearchResponse | null }) {
  return <div className="content"><section className="page-heading"><div><div className="eyebrow">SEMANTIC EVIDENCE EXPLORER</div><h1>Evidence with honest uncertainty.</h1><p>SES dimensions remain inspectable even when calibrated joint probabilities are unavailable.</p></div></section><div className="ses-grid">{['E · event evidence', 'R · relational evidence', 'B · binding evidence', 'J · joint satisfaction', 'C · counterfactual', 'U · uncertainty'].map((label, index) => <div className={`ses-card ${index === 5 ? 'uncertainty-card' : ''}`} key={label}><div className="ses-letter">{label.slice(0, 1)}</div><div><div className="card-heading">{label}</div><strong>{index === 5 ? 'uncalibrated abstention' : 'unavailable'}</strong><p>{index === 5 ? 'Detector failure is not absence.' : 'Awaiting approved calibration.'}</p></div></div>)}</div>{results && <div className="aside-card evidence-callout"><div className="card-heading">ACTIVE RANKING POLICY</div><strong>Similarity-only fallback</strong><p>Combined scores remain null because comparable calibrated SES evidence is not available. The baseline ordering is preserved.</p></div>}</div>
}

function LabView({ readiness }: { readiness: Readiness | null }) {
  return <div className="content"><section className="page-heading"><div><div className="eyebrow">RESEARCH LAB</div><h1>Measure what is ready.</h1><p>Product runtime status is separate from the provisional AudioQuest benchmark and its pending human review.</p></div></section><div className="lab-grid"><div className="lab-card wide"><div className="card-heading">PRODUCT PIPELINE</div><div className="pipeline"><span>upload</span><b>→</b><span>index</span><b>→</b><span>retrieve</span><b>→</b><span>inspect</span></div><div className="lab-note">All live scores are local predictions. No benchmark qrels or held-out records are used by the product library.</div></div><div className="lab-card"><div className="card-heading">BENCHMARK STATUS</div><div className="big-stat">PROVISIONAL<span>human verification pending</span></div><div className="lab-note">Final calibration, qrels and benchmark freezing are not complete.</div></div><div className="lab-card"><div className="card-heading">MODEL READINESS</div>{(readiness?.models ?? []).map((model) => <div className="model-row" key={String(model.name)}><span>{String(model.name)}</span><span className={model.status === 'ready_local' ? 'ready-text' : 'muted-text'}>{String(model.status)}</span></div>)}</div></div></div>
}

function AnnotationView() { return <div className="content empty-page"><div className="empty-orbit">◌</div><h1>Annotation Studio stays separate.</h1><p>Launch the research Streamlit dashboard for blinded review. This product workspace does not expose reviewer records or protected qrels.</p><a className="secondary-button" href="http://localhost:8501" target="_blank" rel="noreferrer">Open local review dashboard ↗</a></div> }

function SettingsView({ readiness, health }: { readiness: Readiness | null; health: Record<string, unknown> | null }) { return <div className="content"><section className="page-heading"><div><div className="eyebrow">SYSTEM STATUS</div><h1>Local, inspectable, bounded.</h1><p>Configuration and readiness facts are surfaced without exposing secrets or protected research artifacts.</p></div></section><div className="settings-grid"><div className="settings-card"><div className="card-heading">HEALTH</div><div className="health-row"><span className="status-dot ready" /> API {String(health?.status ?? 'checking')}</div><div className="health-row"><span className="status-dot ready" /> Storage {String(health?.storage ?? 'checking')}</div><div className="health-row"><span className="status-dot ready" /> Research data isolated</div></div><div className="settings-card"><div className="card-heading">RESEARCH GUARDRAILS</div><ul className="guardrail-list"><li>Human verification pending</li><li>Calibration abstention active</li><li>Held-out records protected</li><li>Model downloads disabled by default</li></ul></div><div className="settings-card"><div className="card-heading">INFERENCE</div><strong>{readiness?.product_inference_enabled ? 'Local checkpoints detected' : 'Local checkpoints not ready'}</strong><p>{readiness?.note}</p></div></div></div> }

export default App
