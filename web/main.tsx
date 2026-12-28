import { useState, useEffect, useRef } from "react";
import {
  ScanSearch,
  Upload,
  Images,
  ExternalLink,
  ArrowUpRight,
} from "lucide-react";
import {
  mount,
  Shell,
  useApi,
  useResult,
  request,
  useDebounce,
  n,
  pct,
  query,
  Heading,
  Select,
  Waiting,
  Export,
  title,
  Modal,
} from "./shared";
type Meta = {
  run_id: string;
  classes: { id: string; query: number; gallery: number }[];
  split_summary: { total: number; gallery: number; query: number };
  upload_limits: { max_bytes: number; allowed_content_types: string[] };
};
type Item = {
  object_id: number;
  thumbnail_url: string;
  title: string;
  artist: string;
  date: string;
  semantic_class: string;
  department: string;
  medium: string;
  object_url: string;
  attribution: string;
  dominant_colors: { hex: string; weight: number }[];
  split: string;
};
type Hit = {
  rank: number;
  score: number;
  item: Item;
  evidence: {
    neural_similarity: number;
    color_hist_similarity: number;
    color_texture_similarity: number;
    baseline_rank: number;
    rank_delta_vs_baseline: number;
  };
};
type Result = {
  run_id: string;
  model: string;
  returned_k: number;
  total_candidates: number;
  elapsed_ms: number;
  hits: Hit[];
};
const methods: Record<string, string> = {
  neural: "Visual features",
  color_texture: "Color and texture",
  color_hist: "Color only",
  random_expected: "Random ranking",
};
const choices = (m: Meta): [string, string][] => [
  ["", "All categories"],
  ...m.classes.map((c) => [c.id, title(c.id)] as [string, string]),
];
function App() {
  const [tab, open] = useState("Search"),
    s = useApi<Meta>("/meta"),
    m = s.data;
  const [detail, show] = useState<{ item: Item; hit?: Hit }>();
  const [sample, choose] = useState<number>();
  return (
    <Shell
      name="LensFind"
      logo={<ScanSearch />}
      tabs={["Search", "Collection", "Evaluation"]}
      tab={tab}
      setTab={open}
      source={
        <>
          Images and metadata ·{" "}
          <a href="https://www.metmuseum.org/hubs/open-access">
            The Metropolitan Museum of Art
          </a>{" "}
          · CC0 1.0 · {m?.run_id}
        </>
      }
    >
      {!m ? (
        <Waiting {...s} />
      ) : tab === "Search" ? (
        <Search m={m} sample={sample} choose={choose} show={show} />
      ) : tab === "Collection" ? (
        <Collection m={m} show={show} />
      ) : (
        <Evaluation m={m} />
      )}
      {detail && (
        <Details
          {...detail}
          close={() => show(undefined)}
          useQuery={() => {
            choose(detail.item.object_id);
            open("Search");
            show(undefined);
            window.scrollTo(0, 0);
          }}
        />
      )}
    </Shell>
  );
}
type Base = { m: Meta; show: (d: { item: Item; hit?: Hit }) => void };
type Props = Base & { sample?: number; choose: (id: number) => void };
function Search(p: Props) {
  const s = useApi<{ items: Item[] }>("/samples");
  if (!s.data) return <Waiting {...s} />;
  return <Workbench {...p} samples={s.data.items} />;
}
function Workbench({
  m,
  show,
  sample,
  choose,
  samples,
}: Props & { samples: Item[] }) {
  const [model, setModel] = useState("neural"),
    [category, filter] = useState(""),
    [k, count] = useState("6");
  const [picker, setPicker] = useState(false),
    [group, focus] = useState("");
  const [upload, setUpload] = useState<{ file: File; preview: string }>(),
    [issue, warn] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const item =
    samples.find((i) => i.object_id === sample) ??
    samples.find((i) => i.object_id === 437191) ??
    samples[0];
  useEffect(
    () => () => {
      if (upload) URL.revokeObjectURL(upload.preview);
    },
    [upload],
  );
  function selectFile(file?: File) {
    if (!file) return;
    if (
      file.size > m.upload_limits.max_bytes ||
      !m.upload_limits.allowed_content_types.includes(file.type)
    ) {
      warn(
        "Choose a JPEG, WebP or PNG file up to 5 MiB. The previous search is unchanged.",
      );
      return;
    }
    warn("");
    setUpload({ file, preview: URL.createObjectURL(file) });
  }
  function selectSample(i: Item) {
    choose(i.object_id);
    setUpload(undefined);
    warn("");
    setPicker(false);
  }
  const params = query({ model, k, semantic_class: category });
  const state = useResult<Result>(
    (upload?.preview ?? item.object_id) + "?" + params,
    (signal) => {
      if (!upload)
        return request(
          "/search/sample/" + item.object_id + "?" + params,
          signal,
        );
      const body = new FormData();
      body.set("file", upload.file, "query");
      new URLSearchParams(params).forEach((v, k) => body.set(k, v));
      return request("/search/upload", signal, { method: "POST", body });
    },
  );
  const d = state.data;
  return (
    <>
      <Heading
        over="The Met   /   Open Access"
        title="Find similar works"
        desc="Choose a reference or upload an image. Inspect each match to see what the models picked up."
      >
        {d && (
          <Export
            name="LensFind matches"
            run={d.run_id}
            context={[
              upload ? "Uploaded image" : "Met object " + item.object_id,
              methods[model],
              category || "All categories",
              "First " + k,
              "The Metropolitan Museum of Art, CC0",
            ].join(" | ")}
            headers={[
              "Rank",
              "Met ID",
              "Category",
              "Similarity",
              "Visual features",
              "Color + texture",
              "Color only",
            ]}
            rows={d.hits.map((h) => [
              h.rank,
              h.item.object_id,
              h.item.semantic_class,
              h.score,
              h.evidence.neural_similarity,
              h.evidence.color_texture_similarity,
              h.evidence.color_hist_similarity,
            ])}
          />
        )}
      </Heading>
      <div className="workspace">
        <aside className="panel stack">
          <div className="between">
            <h2>Reference</h2>
            <span className="chip">
              {upload ? "Upload" : title(item.semantic_class)}
            </span>
          </div>
          <figure>
            <div className="art original">
              <img
                src={upload?.preview ?? item.thumbnail_url}
                alt={upload ? "Uploaded reference" : item.title}
              />
            </div>
            <figcaption>
              {upload ? (
                <>
                  <h3>Your image</h3>
                  <button className="quiet" onClick={() => selectSample(item)}>
                    Clear upload
                  </button>
                </>
              ) : (
                <button className="link" onClick={() => show({ item })}>
                  <strong>{item.title}</strong>
                  <ArrowUpRight />
                </button>
              )}
              {!upload && (
                <small>
                  {item.artist} · {item.date}
                </small>
              )}
            </figcaption>
          </figure>
          <div className="source-actions">
            <button className="primary" onClick={() => setPicker(true)}>
              <Images /> Samples
            </button>
            <button onClick={() => input.current?.click()}>
              <Upload /> Upload
            </button>
            <input
              type="file"
              hidden
              ref={input}
              aria-label="Image file"
              accept={m.upload_limits.allowed_content_types.join(",")}
              onChange={(e) => {
                selectFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </div>
          {issue && (
            <p role="alert" className="warn small">
              {issue}
            </p>
          )}
          <small>
            JPEG, PNG or WebP up to 5 MiB. The local API processes the image in
            memory. Each change to search settings resends the image.
          </small>
          <hr />
          <div className="between">
            <h3>Try another sample</h3>
            <span className="mono muted">{samples.length} available</span>
          </div>
          <div className="strip">
            {m.classes.map((c) => {
              const options = samples.filter((i) => i.semantic_class === c.id);
              const example =
                options[(options.indexOf(item) + 1) % options.length];
              return (
                <button
                  key={c.id}
                  onClick={() => selectSample(example)}
                  aria-label={"Try " + c.id}
                  title={example.title}
                >
                  <img src={example.thumbnail_url} alt="" />
                </button>
              );
            })}
          </div>
        </aside>
        <div className="results stack">
          <div className="filters">
            <Select
              label="Matching method"
              value={model}
              items={Object.entries(methods).filter(
                ([k]) => k !== "random_expected",
              )}
              onChange={setModel}
            />
            <Select
              label="Search within"
              value={category}
              items={choices(m)}
              onChange={filter}
            />
            <Select
              label="Results"
              value={k}
              items={["3", "6", "9", "12", "24"]}
              onChange={count}
            />
          </div>
          {!d ? (
            <Waiting {...state} />
          ) : (
            <>
              <div className="between">
                <h2>Closest matches</h2>
                <small>
                  {d.returned_k} of {d.total_candidates} objects ·{" "}
                  {n(d.elapsed_ms, 1)} ms
                </small>
              </div>
              <div className="tiles">
                {d.hits.map((h) => (
                  <Card
                    key={h.item.object_id}
                    item={h.item}
                    hit={h}
                    onClick={() => show({ item: h.item, hit: h })}
                  />
                ))}
              </div>
              <p className="small">
                The score is cosine similarity from −1 to 1. Higher scores mean
                closer matches within one method. Scores from different methods
                have different scales.
              </p>
            </>
          )}
        </div>
      </div>
      {picker && (
        <Modal label="Choose a reference" close={() => setPicker(false)}>
          <Select
            label="Sample category"
            value={group}
            items={choices(m)}
            onChange={focus}
          />
          <div className="tiles picker">
            {samples
              .filter((i) => !group || i.semantic_class === group)
              .map((i) => (
                <Card
                  key={i.object_id}
                  item={i}
                  onClick={() => selectSample(i)}
                />
              ))}
          </div>
        </Modal>
      )}
    </>
  );
}
function Card({
  item: i,
  hit: h,
  onClick,
}: {
  item: Item;
  hit?: Hit;
  onClick: () => void;
}) {
  return (
    <button className="tile" onClick={onClick}>
      <span className="art">
        <img src={i.thumbnail_url} alt="" />
        {h && <span className="rank">#{h.rank}</span>}
      </span>
      <span className="caption">
        <span className="between">
          <span className="small muted">{i.date}</span>
          {h && (
            <span className="mono emph" title="Cosine similarity">
              {h.score.toFixed(3)}
            </span>
          )}
        </span>
        <strong title={i.title}>{i.title}</strong>
      </span>
    </button>
  );
}
function Details({
  item: i,
  hit: h,
  close,
  useQuery: useAsQuery,
}: {
  item: Item;
  hit?: Hit;
  close: () => void;
  useQuery: () => void;
}) {
  return (
    <Modal label="Object details" close={close}>
      <div className="art original">
        <img src={i.thumbnail_url} alt={i.title} />
      </div>
      <div>
        <span className="eyebrow">
          {title(i.semantic_class)} / {i.date}
        </span>
        <h2>{i.title}</h2>
        <p>
          {i.artist} · {i.medium}
        </p>
      </div>
      <div className="palette" aria-label="Dominant colors">
        {i.dominant_colors.map((c, j) => (
          <div
            key={j}
            title={c.hex + " · " + pct(c.weight)}
            style={{ background: c.hex, flex: c.weight }}
          />
        ))}
      </div>
      {h && (
        <div className="callout">
          <h3>Similarity evidence</h3>
          {Object.entries({
            neural: h.evidence.neural_similarity,
            color_texture: h.evidence.color_texture_similarity,
            color_hist: h.evidence.color_hist_similarity,
          }).map(([key, v]) => (
            <div key={key} className="between">
              <span>{methods[key]}</span>
              <b className="mono">{v.toFixed(4)}</b>
            </div>
          ))}
          <p>
            Ranked #{h.rank} here and #{h.evidence.baseline_rank} with color
            only.
          </p>
        </div>
      )}
      <small>{i.attribution}</small>
      <div className="between">
        <a className="btn" href={i.object_url} target="_blank" rel="noreferrer">
          View at The Met <ExternalLink />
        </a>
        {i.split === "query" && (
          <button className="primary" onClick={useAsQuery}>
            Use as reference
          </button>
        )}
      </div>
    </Modal>
  );
}
function Collection({ m, show }: Base) {
  const [text, search] = useState(""),
    [group, set] = useState(""),
    [split, pick] = useState("all");
  const state = useApi<{ items: Item[]; total: number }>(
    "/gallery?" +
      query({
        limit: 200,
        split,
        semantic_class: group,
        q: useDebounce(text).trim(),
      }),
  );
  return (
    <>
      <Heading
        over="Browse the collection"
        title="Objects from The Met"
        desc={
          m.split_summary.gallery +
          " gallery works and " +
          m.split_summary.query +
          " separate references. Choose a reference object to start a new search."
        }
      />
      <div className="filters">
        <label className="field grow">
          Search the collection
          <input
            type="search"
            value={text}
            placeholder="Title, artist or material"
            maxLength={120}
            onChange={(e) => search(e.target.value)}
          />
        </label>
        <Select
          label="Category"
          value={group}
          items={choices(m)}
          onChange={set}
        />
        <Select
          label="Object set"
          value={split}
          onChange={pick}
          items={[
            ["all", "All works"],
            ["query", "References"],
            ["gallery", "Searchable gallery"],
          ]}
        />
      </div>
      {!state.data ? (
        <Waiting {...state} />
      ) : (
        <>
          <b className="muted small" role="status">
            {state.data.total} objects found
          </b>
          {!state.data.total && (
            <p>Try a shorter search or a different category.</p>
          )}
          <div className="tiles collection">
            {state.data.items.map((item) => (
              <Card
                key={item.object_id}
                item={item}
                onClick={() => show({ item })}
              />
            ))}
          </div>
        </>
      )}
    </>
  );
}
type Score = {
  model_id: string;
  mAP: number;
  "hit@1": number;
  "precision@5": number;
  "recall@5": number;
  "recall@10": number;
};
function Evaluation({ m }: { m: Meta }) {
  const s = useApi<{ leaderboard: Score[] }>("/evaluation"),
    [metric, change] = useState<"mAP" | "precision@5" | "recall@5">("mAP");
  if (!s.data) return <Waiting {...s} />;
  const rows = s.data.leaderboard;
  return (
    <>
      <Heading
        over="Retrieval quality"
        title="How well does search work?"
        desc={
          "Measured on " +
          m.split_summary.query +
          " held-out references against " +
          m.split_summary.gallery +
          " other works. Each query has " +
          m.classes[0].gallery +
          " relevant objects in its category."
        }
      >
        <Export
          name="LensFind retrieval"
          run={m.run_id}
          context="Same-category relevance | Met collection | Held-out queries"
          headers={[
            "Model",
            "mAP",
            "Hit@1",
            "Precision@5",
            "Recall@5",
            "Recall@10",
          ]}
          rows={rows.map((r) => [
            methods[r.model_id],
            r.mAP,
            r["hit@1"],
            r["precision@5"],
            r["recall@5"],
            r["recall@10"],
          ])}
        />
      </Heading>
      <div className="two">
        <section className="panel stack">
          <h2>Method comparison</h2>
          <div className="seg">
            {(["mAP", "precision@5", "recall@5"] as const).map((k) => (
              <button
                key={k}
                aria-pressed={k === metric}
                onClick={() => change(k)}
              >
                {k}
              </button>
            ))}
          </div>
          {rows.map((r) => (
            <div className="score" key={r.model_id}>
              <div className="between">
                <b>{methods[r.model_id]}</b>
                <span className="mono">{r[metric].toFixed(4)}</span>
              </div>
              <span className="meter">
                <i style={{ width: pct(r[metric], 3) }} />
              </span>
            </div>
          ))}
        </section>
        <section className="panel prose">
          <h2>Reading the scores</h2>
          <p>
            Visual features come from a pretrained MobileNetV3 network. The two
            simpler methods match color distributions, with one also using edges
            and spatial layout. Random ranking is a calculated expectation.
          </p>
          <p>
            Mean average precision (mAP) rewards ranking relevant objects near
            the top across all queries. Precision@5 asks how many of five
            results are relevant. Recall@5 asks what share of all relevant
            objects those five recover, so the ceiling here is{" "}
            {pct(5 / m.classes[0].gallery)}.
          </p>
          <p>
            The evaluation uses category agreement. It cannot tell whether two
            objects share a maker or whether a visitor likes the match. Uploads
            are outside this benchmark.
          </p>
        </section>
      </div>
      <section className="panel">
        <h2>All metrics</h2>
        <div className="tablebox">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>mAP</th>
                <th>Hit@1</th>
                <th>Precision@5</th>
                <th>Recall@5</th>
                <th>Recall@10</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.model_id}>
                  <td>{methods[r.model_id]}</td>
                  <td>{r.mAP}</td>
                  <td>{pct(r["hit@1"])}</td>
                  <td>{pct(r["precision@5"])}</td>
                  <td>{pct(r["recall@5"])}</td>
                  <td>{pct(r["recall@10"])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
mount(<App />);
