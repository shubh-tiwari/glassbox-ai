export interface TabDef {
  readonly id: string;
  readonly label: string;
  readonly href: string;
}

/** Page-level tabs. Each tab is a link, so a tab can be bookmarked and the back button works. */
export function Tabs({ tabs, active, label }: { tabs: readonly TabDef[]; active: string; label: string }) {
  return (
    <nav className="tabs" aria-label={label}>
      {tabs.map((tab) => (
        <a key={tab.id} href={tab.href} aria-current={tab.id === active ? "page" : undefined}>
          {tab.label}
        </a>
      ))}
    </nav>
  );
}
