import { useSyncExternalStore } from "react";
import { useResource, type Catalog } from "./data/api";
import { DiscoveriesList } from "./components/Discoveries";
import { DossierView } from "./components/DossierView";
import { Library, Reader, Search } from "./components/Library";
import { Inspector } from "./components/Inspector";
import { Relations } from "./components/Relations";
import { EditionStories, StoriesExplorer } from "./components/Stories";
import { Resource, ViewHeader } from "./components/SharedUI";
import "./index.css";

function subscribe(cb: () => void) {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
}
function go(id: string, end = "") {
  location.hash = new URLSearchParams({ id, end }).toString();
  window.scrollTo(0, 0);
}
function CatalogPage({ id, end, catalog }: { id: string; end: string; catalog: Catalog }) {
  if (id === "library") return <Library catalog={catalog} open={go} />;
  if (id === "search") return <Search catalog={catalog} open={go} />;
  if (id.startsWith("edition/")) {
    const edition = catalog.editions.find((e) => e.id === id.slice(8));
    if (!edition) return <p>Unknown edition.</p>;
    return (
      <>
        <ViewHeader title={edition.work} detail={edition.tradition} />
        <p>
          {edition.edition} · {edition.language}
        </p>
        <EditionStories editionId={edition.id} open={go} />
        <Reader id={edition.id} focus={end} open={go} />
        <details>
          <summary>Edition graph</summary>
          <Relations id={id} open={go} />
        </details>
      </>
    );
  }
  if (id.startsWith("work/"))
    return (
      <>
        <ViewHeader title={id.split("/")[1]} detail="Graph node" />
        <Relations id={id} open={go} />
      </>
    );
  return <Inspector id={id} end={end} catalog={catalog} open={go} />;
}
function MainView({ id, end }: { id: string; end: string }) {
  const needsCatalog =
    id !== "discoveries" && id !== "stories" && !id.startsWith("dossier/");
  const query = useResource<Catalog>("/catalog", {}, needsCatalog);
  if (id === "discoveries") return <DiscoveriesList open={go} />;
  if (id.startsWith("dossier/")) return <DossierView id={id.slice(8)} open={go} />;
  if (id === "stories") return <StoriesExplorer open={go} />;
  return (
    <Resource query={query}>
      {(catalog) => <CatalogPage id={id} end={end} catalog={catalog} />}
    </Resource>
  );
}
export function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const params = new URLSearchParams(hash.slice(1));
  const id = params.get("id") || "discoveries",
    end = params.get("end") || "";
  return (
    <div className="shell">
      <aside>
        <a className="brand" href="#id=discoveries">
          Sutra
          <br />
          Orbis Mana
        </a>
        <nav aria-label="Research library">
          {[
            ["discoveries", "Discoveries"],
            ["stories", "Extracted stories"],
            ["library", "Corpus library"],
            ["search", "Text search"],
          ].map(([k, v]) => (
            <a
              key={k}
              href={"#id=" + k}
              aria-current={
                id === k || (k === "discoveries" && id.startsWith("dossier/")) ? "page" : undefined
              }
            >
              {v}
            </a>
          ))}
        </nav>
        <p className="aside-note">Comparative text research</p>
      </aside>
      <main id="main">
        <MainView key={hash} id={id} end={end} />
      </main>
    </div>
  );
}
