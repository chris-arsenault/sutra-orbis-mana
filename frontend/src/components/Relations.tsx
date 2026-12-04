import { useState } from "react";
import { useResource, type Edge, type Open } from "../data/api";
import { Resource } from "./SharedUI";
import { Pager } from "./Library";

export function Relations({ id, open }: { id: string; open: Open }) {
  const [offset, setOffset] = useState(0);
  const query = useResource<{ edges: Edge[]; more: boolean }>("/graph", {
    id,
    offset: String(offset),
  });
  return (
    <section>
      <h2>Graph neighborhood</h2>
      <Resource query={query}>
        {(graph) => (
          <>
            {!graph.edges.length && (
              <p className="empty-state">No recorded relationships for this node.</p>
            )}
            <ul className="edges">
              {graph.edges.map((e) => (
                <li key={[e.src, e.dst, e.kind].join("|")}>
                  <span className="eyebrow">
                    {e.src === id ? "Outgoing" : "Incoming"} · {e.kind}
                  </span>
                  <button onClick={() => open(e.target)}>{e.label}</button>
                  <small>
                    {e.evidence} {e.score !== null && e.score.toFixed(3)}
                  </small>
                  <details>
                    <summary>Method</summary>
                    <code>{e.method}</code>
                  </details>
                </li>
              ))}
            </ul>
            <Pager offset={offset} more={graph.more} set={setOffset} />
          </>
        )}
      </Resource>
    </section>
  );
}
