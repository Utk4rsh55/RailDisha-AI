import React, { useState } from 'react'
import {
  ArrowRight,
  MapPin,
  TrainFront,
  Clock3,
  ChartNoAxesColumn,
  Route,
  Sparkles,
} from 'lucide-react'

function Running({ status, demo }) {
  if (!status) return null
  const { delay, location, next, state, live, updated, exceptions } = status
  const showDelay = Number.isFinite(delay) && !/cancel|not started/i.test(state)
  return (
    <div className="running">
      <div className="status-line">
        <strong>{state}</strong>
        {showDelay && (
          <span className={'badge ' + (delay > 0 ? 'late' : '')}>
            <i />
            {delay > 0 ? delay + ' min late' : delay === 0 ? 'On time' : -delay + ' min early'}
          </span>
        )}
        <small>
          {(demo ? 'Demo snapshot' : live ? 'RailRadar live' : 'No live signal') +
            (updated
              ? ' · ' +
                new Date(updated).toLocaleString('en-IN', {
                  timeZone: 'Asia/Kolkata',
                  dateStyle: 'medium',
                  timeStyle: 'short',
                }) +
                ' IST'
              : '')}
        </small>
      </div>
      {location && (
        <div className="position">
          <MapPin />
          Last reported near {location}
          {next && ' · Next stop ' + next}
        </div>
      )}
      {!!exceptions && <p>Service changes reported. Check with Indian Railways before travelling.</p>}
    </div>
  )
}

function Bars({ title, rows, trips = false, sortRate = false, signed = false }) {
  const max = sortRate ? 100 : Math.max(1, ...rows.map((s) => Math.abs(s.avg)))
  return (
    <div className="bars">
      <h4>{title}</h4>
      {rows.map((s) => (
        <div className="bar-row" key={s.label}>
          <span>{s.label}</span>
          <div aria-hidden="true">
            <i
              className={signed && s.avg <= 0 ? 'recover' : ''}
              style={{
                width:
                  Math.max(4, ((sortRate ? s.percent : Math.abs(s.avg)) / max) * 100) + '%',
              }}
            />
          </div>
          <small>
            {signed ? (s.avg >= 0 ? '+' : '') + s.avg + ' min · ' + s.percent + '% worsened' : null}
            {!signed && sortRate ? s.late + '/' + s.count + ' late · ' : ''}
            {!signed && (
              <>
                {s.avg} min
                {!sortRate && s.count ? ' · ' + s.count + (trips ? ' trips' : ' stops') : ''}
              </>
            )}
          </small>
        </div>
      ))}
    </div>
  )
}

function MLInsight({ prediction }) {
  if (!prediction) return <p>Not enough live or historical signal for an ML forecast.</p>
  const { expected_delay_min, late_probability, risk_level, top_drivers, model_info, grounded_on_live } =
    prediction
  const maxImpact = Math.max(1, ...(top_drivers || []).map((d) => Math.abs(d.impact_min)))
  return (
    <div className="ml-panel">
      <div className="ml-summary">
        <div>
          <small>Predicted arrival delay</small>
          <strong>{expected_delay_min} min</strong>
        </div>
        <div>
          <small>Late arrival risk (&gt;0 min)</small>
          <strong>
            {late_probability}% ({risk_level})
          </strong>
        </div>
        <div>
          <small>Model &amp; validation</small>
          <strong>
            {model_info?.regressor || 'LightGBM'}
            {model_info?.mae_minutes != null ? ` · MAE ${model_info.mae_minutes}m` : ''}
            {model_info?.roc_auc != null ? ` · AUC ${model_info.roc_auc}` : ''}
          </strong>
        </div>
      </div>
      {!grounded_on_live && (
        <p className="ml-note">
          Live delay was unavailable; forecast uses historical route and schedule priors.
        </p>
      )}
      {top_drivers?.length > 0 && (
        <div className="bars">
          <h4>Top SHAP delay drivers (minutes impact)</h4>
          {top_drivers.map((d) => (
            <div className="bar-row" key={d.feature}>
              <span>{d.label}</span>
              <div aria-hidden="true">
                <i
                  className={d.impact_min <= 0 ? 'recover' : ''}
                  style={{ width: Math.max(5, (Math.abs(d.impact_min) / maxImpact) * 100) + '%' }}
                />
              </div>
              <small>{(d.impact_min >= 0 ? '+' : '') + d.impact_min} min</small>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function Comparison({ comparison }) {
  if (!comparison?.trains?.length) return null
  return (
    <div className="comparison">
      <h4>Side-by-side train comparison</h4>
      <div className="compare-grid">
        {comparison.trains.map((t) => (
          <div
            key={t.number}
            className={'compare-card ' + (comparison.more_punctual === t.number ? 'winner' : '')}
          >
            <strong>
              {t.number} · {t.name}
            </strong>
            <small>
              Avg delay: {t.avg_delay != null ? t.avg_delay + ' min' : 'N/A'}
              {t.trip_count ? ` · ${t.late_count}/${t.trip_count} late (${t.late_percent}%)` : ''}
            </small>
            {t.top_segment && (
              <small>
                Top segment: {t.top_segment.label} ({t.top_segment.avg >= 0 ? '+' : ''}
                {t.top_segment.avg} min)
              </small>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

function Details({ stats, intent, prediction }) {
  const initialTab =
    intent === 'time'
      ? 'Day & time'
      : intent === 'stations'
        ? stats.segments?.length
          ? 'Segments'
          : 'Stations'
        : intent === 'predict' && prediction
          ? 'ML Insight'
          : 'Trips'
  const [tab, setTab] = useState(initialTab)
  const { arrivals, days, weekdays, hours, stations, segments, date_range } = stats
  const tabs = ['Trips']
  if (segments?.length) tabs.push('Segments')
  tabs.push('Stations', 'Day & time')
  if (prediction) tabs.push('ML Insight')

  return (
    <div className="details">
      <div className="tabs">
        {tabs.map((label) => (
          <button key={label} aria-pressed={tab === label} onClick={() => setTab(label)}>
            {label}
          </button>
        ))}
      </div>
      {tab === 'Trips' ? (
        <>
          <h4>
            Destination delay by departure date · minutes
            {date_range ? ` (${date_range.start} to ${date_range.end})` : ''}
          </h4>
          <div className="columns">
            {arrivals
              .slice()
              .reverse()
              .map(({ date, delay }) => {
                const value = Math.max(0, delay)
                const label = new Date(date).toLocaleDateString('en-GB', {
                  day: 'numeric',
                  month: 'short',
                  timeZone: 'UTC',
                })
                return (
                  <div key={date} title={date + ' · ' + value + ' min delay'}>
                    <strong>{value}</strong>
                    <i
                      style={{
                        height:
                          Math.max(4, (value / Math.max(1, ...arrivals.map((a) => a.delay))) * 80) +
                          'px',
                      }}
                    />
                    <small>{label}</small>
                  </div>
                )
              })}
          </div>
        </>
      ) : tab === 'Segments' ? (
        <Bars title="Route segment delay added or recovered (mean minutes)" rows={segments} signed />
      ) : tab === 'Stations' ? (
        <Bars title="Late arrivals and average delay by station" rows={stations} sortRate />
      ) : tab === 'ML Insight' ? (
        <MLInsight prediction={prediction} />
      ) : (
        <>
          <Bars rows={days} title="Average destination delay by departure day" trips />
          <Bars rows={hours} title="Average stop delay by scheduled arrival time · IST" />
          <Bars rows={weekdays} title="Average destination delay by day of the week" trips />
        </>
      )}
    </div>
  )
}

export function Report({ data, bookmark }) {
  const { train, text, intent, stats, aggregate, status, prediction, comparison, demo, history_source } =
    data
  const topSegment = stats?.segments?.[0]
  const topStation = stats?.stations?.[0] || aggregate?.stations?.[0]

  return (
    <div className="report">
      <div className="report-title">
        <span className="number">
          <TrainFront />
          {train.number}
        </span>
        <h3>{train.name}</h3>
        {bookmark(train)}
      </div>
      {train.from && train.to && (
        <div className="route">
          {train.from}
          <ArrowRight />
          {train.to}
        </div>
      )}
      <Running status={status} demo={demo} />
      <p>{text}</p>
      {comparison && <Comparison comparison={comparison} />}
      {stats ? (
        <>
          <div className="stats">
            <span>
              <Clock3 />
              <b>{stats.avg} min</b> avg delay
            </span>
            <span>
              <ChartNoAxesColumn />
              <b>
                {stats.late} of {stats.count}
              </b>{' '}
              trips late ({stats.percent}%)
            </span>
            {topStation && (
              <span>
                <MapPin />
                <b>{topStation.label}</b> ({topStation.percent}% late)
              </span>
            )}
            {topSegment && (
              <span>
                <Route />
                <b>{topSegment.label}</b> ({topSegment.avg >= 0 ? '+' : ''}
                {topSegment.avg} min)
              </span>
            )}
            {prediction && (
              <span>
                <Sparkles />
                <b>{prediction.expected_delay_min} min</b> ML forecast ({prediction.late_probability}
                % risk)
              </span>
            )}
          </div>
          {history_source && (
            <p className="ml-note">
              Historical source: {history_source}
              {stats.date_range ? ` · ${stats.date_range.start} to ${stats.date_range.end}` : ''}
            </p>
          )}
          <Details stats={stats} intent={intent} prediction={prediction} />
        </>
      ) : (
        aggregate && (
          <>
            <h4>RailRadar route averages</h4>
            <div className="stats">
              {Number.isFinite(aggregate.avg) && (
                <span>
                  <Clock3 />
                  <b>{aggregate.avg} min</b> avg arrival delay
                </span>
              )}
              {Number.isFinite(aggregate.punctual) && (
                <span>
                  <b>{aggregate.punctual}%</b> punctuality
                </span>
              )}
              {topStation && (
                <span>
                  <Route />
                  <b>{topStation.label}</b> ({topStation.avg} min avg)
                </span>
              )}
              {prediction && (
                <span>
                  <Sparkles />
                  <b>{prediction.expected_delay_min} min</b> ML forecast ({prediction.late_probability}
                  % risk)
                </span>
              )}
            </div>
            {aggregate.stations.length > 0 && (
              <Bars title="Highest average station delays" rows={aggregate.stations.slice(0, 6)} />
            )}
            {prediction && <MLInsight prediction={prediction} />}
          </>
        )
      )}
    </div>
  )
}
