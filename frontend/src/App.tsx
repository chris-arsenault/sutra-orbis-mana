import { useSyncExternalStore } from "react";
import { useResource, type Catalog } from "./data/api";
import { ArchetypesView } from "./components/Archetypes";
import { DiscoveriesList } from "./components/Discoveries";
import { DossierView } from "./components/DossierView";
import { Library, Reader, Search } from "./components/Library";
import { Inspector } from "./components/Inspector";
import { Relations } from "./components/Relations";
import { EditionStories, StoriesExplorer } from "./components/Stories";
import { TraditionMapView } from "./components/TraditionMap";
import { ReportView } from "./components/report/ReportView";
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
function renderSnapshotView(id: string, end: string) {
  if (id === "report" || id.startsWith("report/")) {
    return <ReportView slug={id.startsWith("report/") ? id.slice(7) : "overview"} open={go} />;
  }
  if (id === "archetypes") return <ArchetypesView initialTradition={end} open={go} />;
  if (id === "discoveries") return <DiscoveriesList open={go} />;
  if (id === "traditions") return <TraditionMapView open={go} />;
  if (id.startsWith("dossier/")) return <DossierView id={id.slice(8)} open={go} />;
  if (id === "stories") return <StoriesExplorer open={go} />;
  return null;
}
function MainView({ id, end }: { id: string; end: string }) {
  const snapshotView = renderSnapshotView(id, end);
  const query = useResource<Catalog>("/catalog", {}, snapshotView === null);
  if (snapshotView !== null) return snapshotView;
  return (
    <Resource query={query}>
      {(catalog) => <CatalogPage id={id} end={end} catalog={catalog} />}
    </Resource>
  );
}
export function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const params = new URLSearchParams(hash.slice(1));
  const id = params.get("id") || "archetypes",
    end = params.get("end") || "";
  return (
    <div className="shell">
      <aside>
        <a className="brand" href="#id=archetypes">
          Sutra
          <br />
          Orbis Mana
        </a>
        <nav aria-label="Research library">
          {[
            ["archetypes", "Archetypes"],
            ["discoveries", "3-lens matches"],
            ["traditions", "Tradition map"],
            ["report", "Research report"],
            ["stories", "Extracted stories"],
            ["library", "Corpus library"],
            ["search", "Text search"],
          ].map(([k, v]) => (
            <a
              key={k}
              href={"#id=" + k}
              aria-current={
                id === k ||
                (k === "discoveries" && id.startsWith("dossier/")) ||
                (k === "report" && id.startsWith("report/"))
                  ? "page"
                  : undefined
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
