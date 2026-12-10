import { type Open } from "../../data/api";
import { ViewHeader } from "../SharedUI";
import { CorpusChapter, MethodsChapter, OverviewChapter } from "./ReportChaptersA";
import { ArchetypesChapter, LimitsNextChapter, TraditionsChapter } from "./ReportChaptersB";
import { REPORT_CHAPTERS } from "./reportData";

function ChapterContent({ slug, open }: { slug: string; open: Open }) {
  if (slug === "corpus") return <CorpusChapter open={open} />;
  if (slug === "methods") return <MethodsChapter open={open} />;
  if (slug === "archetypes") return <ArchetypesChapter open={open} />;
  if (slug === "traditions") return <TraditionsChapter open={open} />;
  if (slug === "limits") return <LimitsNextChapter open={open} />;
  return <OverviewChapter open={open} />;
}

export function ReportView({ slug, open }: { slug: string; open: Open }) {
  const idx = Math.max(
    0,
    REPORT_CHAPTERS.findIndex((c) => c.slug === slug),
  );
  const current = REPORT_CHAPTERS[idx];
  const prev = idx > 0 ? REPORT_CHAPTERS[idx - 1] : null;
  const next = idx < REPORT_CHAPTERS.length - 1 ? REPORT_CHAPTERS[idx + 1] : null;

  return (
    <div className="report-shell">
      <ViewHeader
        title={current.title}
        detail={`Research report · Chapter ${current.num} of 0${REPORT_CHAPTERS.length}`}
      />
      <nav className="report-toc" aria-label="Report chapters">
        {REPORT_CHAPTERS.map((ch) => (
          <button
            key={ch.slug}
            className="report-toc-btn"
            aria-current={ch.slug === current.slug ? "page" : undefined}
            onClick={() => open("report/" + ch.slug)}
          >
            <span className="toc-num">{ch.num}</span> {ch.shortTitle}
          </button>
        ))}
      </nav>
      <ChapterContent slug={current.slug} open={open} />
      <footer className="report-pager">
        <div>
          {prev && (
            <button className="primary" onClick={() => open("report/" + prev.slug)}>
              ← {prev.num} {prev.shortTitle}
            </button>
          )}
        </div>
        <div>
          {next && (
            <button className="primary" onClick={() => open("report/" + next.slug)}>
              {next.num} {next.shortTitle} →
            </button>
          )}
        </div>
      </footer>
    </div>
  );
}
