import { buildIndex, rank } from "./retrieval.js";

/**
 * Which tool does an agent pick? A catalogue of real definitions is scored against real requests.
 * The search sees words only. The model also knows some words with the same meaning (TOOL_MEANINGS).
 * How a score turns into a choice is an assumption: a softmax over the scores of the loaded tools and "no tool".
 */
export type ToolWording = "vague" | "clear";
export type ToolLoading = "all" | "swap" | "append";

export interface ToolDesign {
  /** Tools connected: whole apps of 8 tools each. */
  readonly connected: number;
  readonly wording: ToolWording;
  /** Look-alike tools are joined into one. */
  readonly merged: boolean;
  /** all: every definition in every prompt. swap: the best k replace the last ones. append: the best k are added at the end. */
  readonly loading: ToolLoading;
  readonly k: number;
}

export const TOOL_CHOICE = {
  /** Score at which "no tool" competes with the tools. */
  noTool: 0.25,
  /** A smaller number means a model that follows the best score more strictly. */
  temperature: 0.04,
  /** Instructions and the user's task, in tokens. */
  base: 1_200,
  /** What each step adds to the conversation: the call and its result, in tokens. */
  perStep: 500,
  /** Price of a token read from the prompt cache, against a new one. */
  cachedPrice: 0.1,
  charsPerToken: 4,
  perApp: 8,
  /** The requests only ever need the first six apps. */
  neededApps: 6,
} as const;

type ToolAction = "search" | "create" | "update" | "delete";
const ACTIONS: readonly ToolAction[] = ["search", "create", "update", "delete"];

interface ToolThing {
  /** Plural, as in the tool's name. */
  readonly name: string;
  readonly one: string;
  /** What it is, in the words a user would say. */
  readonly gloss: string;
  readonly verbs?: Partial<Record<ToolAction, string>>;
}

export interface ToolApp {
  readonly id: string;
  readonly name: string;
  readonly things: readonly [ToolThing, ToolThing];
}

const thing = (name: string, one: string, gloss: string, verbs?: ToolThing["verbs"]): ToolThing => ({ name, one, gloss, ...(verbs ? { verbs } : {}) });

export const TOOL_APPS: readonly ToolApp[] = [
  { id: "email", name: "Email", things: [thing("emails", "email", "an email, mail or message in the inbox", { create: "send" }), thing("filters", "filter", "a rule that sorts incoming mail", {})] },
  { id: "calendar", name: "Calendar", things: [thing("events", "event", "a meeting, call or appointment on a day in the calendar"), thing("bookings", "booking", "a reserved meeting room or desk in the office")] },
  { id: "chat", name: "Chat", things: [thing("messages", "message", "a chat message in a team channel", { create: "post" }), thing("reminders", "reminder", "a reminder that pops up later")] },
  { id: "files", name: "Files", things: [thing("documents", "document", "a document, slide deck or spreadsheet in the shared drive", { search: "find" }), thing("folders", "folder", "a folder and who it is shared with")] },
  { id: "wiki", name: "Wiki", things: [thing("docs", "doc", "a company guide, policy or how-to page"), thing("comments", "comment", "a comment under a page")] },
  { id: "people", name: "People", things: [thing("employees", "employee", "a colleague, their team, manager and phone number"), thing("absences", "absence", "a holiday, vacation or sick day")] },
  { id: "help", name: "Help desk", things: [thing("kb", "article", "a help article, guide or how-to page", { search: "query" }), thing("tickets", "ticket", "a support ticket from a customer")] },
  { id: "tasks", name: "Tasks", things: [thing("tasks", "task", "a task or to-do with an owner and a due day"), thing("projects", "project", "a project and its members")] },
  { id: "code", name: "Code", things: [thing("issues", "issue", "a bug or feature request in a code repository"), thing("branches", "branch", "a branch of the code")] },
  { id: "crm", name: "Customers", things: [thing("contacts", "contact", "a person at a customer, with email and phone number"), thing("deals", "deal", "a sale in progress and its value")] },
  { id: "billing", name: "Billing", things: [thing("invoices", "invoice", "an invoice sent to a customer"), thing("refunds", "refund", "money paid back to a customer")] },
  { id: "expenses", name: "Expenses", things: [thing("receipts", "receipt", "a photo of a receipt"), thing("claims", "claim", "a claim for costs you paid yourself")] },
  { id: "travel", name: "Travel", things: [thing("trips", "trip", "a flight or train ticket"), thing("hotels", "hotel booking", "a hotel stay on a trip")] },
  { id: "hiring", name: "Hiring", things: [thing("candidates", "candidate", "a person who applied for a job"), thing("interviews", "interview", "an interview with a candidate on a day")] },
  { id: "forms", name: "Forms", things: [thing("surveys", "survey", "a survey with questions"), thing("answers", "answer", "an answer to a survey")] },
  { id: "shop", name: "Shop", things: [thing("orders", "order", "an order from the web shop"), thing("products", "product", "a product, its price and photos")] },
  { id: "stock", name: "Warehouse", things: [thing("items", "item", "a box on a warehouse shelf"), thing("suppliers", "supplier", "a company that delivers to the warehouse")] },
  { id: "reports", name: "Reports", things: [thing("dashboards", "dashboard", "a dashboard with charts"), thing("metrics", "metric", "a number tracked every day")] },
  { id: "ads", name: "Adverts", things: [thing("campaigns", "campaign", "an advert campaign and its budget"), thing("audiences", "audience", "a group of people who see an advert")] },
  { id: "site", name: "Website", things: [thing("pages", "page", "a public page of the website"), thing("banners", "banner", "a banner at the top of the website")] },
  { id: "alerts", name: "Monitoring", things: [thing("alerts", "alert", "an alarm that fires when a server fails"), thing("incidents", "incident", "an outage and its timeline")] },
  { id: "legal", name: "Contracts", things: [thing("contracts", "contract", "a contract with a partner"), thing("signatures", "signature", "a request to sign a contract")] },
  { id: "learning", name: "Learning", things: [thing("courses", "course", "a training course"), thing("certificates", "certificate", "a certificate for a finished course")] },
  { id: "devices", name: "Devices", things: [thing("laptops", "laptop", "a laptop and who uses it"), thing("licences", "licence", "a software licence")] },
  { id: "sales", name: "Sales calls", things: [thing("calls", "call", "a recording of a talk with a buyer"), thing("notes", "note", "a note taken in a talk with a buyer")] },
];

/** Three tools that all find a page or document, by their clear names, and the one tool that can stand in for them. */
export const TOOL_TWINS = {
  members: ["files_find_documents", "wiki_search_docs", "help_query_kb"],
  clear: "library_search",
  vague: "search_docs",
} as const;

export interface CatalogueTool {
  /** The clear name, the same in every wording. */
  readonly id: string;
  readonly app: string;
  readonly name: string;
  readonly description: string;
  /** The JSON that is sent to the model. */
  readonly definition: string;
  readonly tokens: number;
  /** What the tool can find or do, line by line. A tool is as relevant as its best line. */
  readonly lines: readonly string[];
  /** The tools this one stands for: itself, or the look-alikes that were joined. */
  readonly covers: readonly string[];
}

const LEAD: Readonly<Record<ToolAction, string>> = { search: "Find or look up", create: "Create, add or set up", update: "Change, edit or move", delete: "Delete, cancel or remove" };
const VAGUE_LEAD: Readonly<Record<ToolAction, string>> = { search: "Searches", create: "Creates", update: "Updates", delete: "Deletes" };
const PARAMETERS: Readonly<Record<ToolAction, Readonly<Record<string, string>>>> = {
  search: { query: "string", limit: "integer" },
  create: { fields: "object" },
  update: { id: "string", fields: "object" },
  delete: { id: "string" },
};

function defineTool(id: string, app: string, name: string, lines: readonly string[], parameters: Readonly<Record<string, string>>, covers: readonly string[]): CatalogueTool {
  const description = lines.join(" ");
  const properties = Object.fromEntries(Object.entries(parameters).map(([key, type]) => [key, { type }]));
  const definition = JSON.stringify({ name, description, input_schema: { type: "object", properties, required: Object.keys(parameters).slice(0, 1) } });
  return { id, app, name, description, definition, tokens: Math.ceil(definition.length / TOOL_CHOICE.charsPerToken), lines, covers };
}

/** Every tool the agent is connected to, app by app. */
export function toolCatalogue({ connected, wording, merged }: Pick<ToolDesign, "connected" | "wording" | "merged">): CatalogueTool[] {
  const tools = TOOL_APPS.slice(0, Math.round(connected / TOOL_CHOICE.perApp)).flatMap((app) =>
    app.things.flatMap((item) =>
      ACTIONS.map((action) => {
        const short = `${item.verbs?.[action] ?? action}_${action === "search" ? item.name : item.one.replace(" ", "_")}`;
        const id = `${app.id}_${short}`;
        const clear = `${item.verbs?.[action] && action === "create" ? "Write and send" : LEAD[action]} ${item.gloss}.`;
        return defineTool(id, app.id, wording === "clear" ? id : short, [wording === "clear" ? clear : `${VAGUE_LEAD[action]} ${item.name}.`], PARAMETERS[action], [id]);
      }),
    ),
  );
  if (!merged) return tools;
  const members = tools.filter((t) => (TOOL_TWINS.members as readonly string[]).includes(t.id));
  if (members.length < 2) return tools;
  const name = wording === "clear" ? TOOL_TWINS.clear : TOOL_TWINS.vague;
  const one = defineTool(TOOL_TWINS.clear, members[0]!.app, name, members.flatMap((t) => t.lines), { query: "string", where: "string", limit: "integer" }, members.map((t) => t.id));
  return tools.flatMap((t) => (t === members[0] ? [one] : members.includes(t) ? [] : [t]));
}

export interface ToolRequest {
  readonly text: string;
  /** Clear name of the right tool. null: no tool fits, and the model should say so. */
  readonly right: string | null;
}

/** One day of requests, in the order they arrive. */
export const TOOL_REQUESTS: readonly ToolRequest[] = [
  { text: "Set up a meeting with Priya on Thursday", right: "calendar_create_event" },
  { text: "Find the policy on taxis", right: "wiki_search_docs" },
  { text: "Send Tom an email to say I am late", right: "email_send_email" },
  { text: "Who is Mia's manager?", right: "people_search_employees" },
  { text: "Set a reminder to water the plants", right: "chat_create_reminder" },
  { text: "Tell the design channel that lunch is here", right: "chat_post_message" },
  { text: "What is 12 times 9?", right: null },
  { text: "Find the slides from the spring launch", right: "files_find_documents" },
  { text: "Move my dentist appointment to Friday", right: "calendar_update_event" },
  { text: "I am sick today, please record it", right: "people_create_absence" },
  { text: "Reserve a room for ten people", right: "calendar_create_booking" },
  { text: "Find the mail from the bank", right: "email_search_emails" },
  { text: "Give Lena access to the budget folder", right: "files_update_folder" },
  { text: "Is there a guide to the coffee machine?", right: "wiki_search_docs" },
  { text: "Cancel the call with Omar", right: "calendar_delete_event" },
  { text: "Translate good morning into French", right: null },
  { text: "Look up the phone number of my colleague Ben", right: "people_search_employees" },
  { text: "Start a new spreadsheet for the party", right: "files_create_document" },
  { text: "Delete the message I posted in the team channel", right: "chat_delete_message" },
  { text: "Which meetings do I have on Monday?", right: "calendar_search_events" },
  { text: "Put newsletters in a separate place when they arrive in my inbox", right: "email_create_filter" },
  { text: "Free the desk I reserved", right: "calendar_delete_booking" },
  { text: "Take back my holiday in May", right: "people_delete_absence" },
  { text: "Add a page that explains how to order pens", right: "wiki_create_doc" },
];

/** Words that the model treats as the same. The search does not have this list. */
export const TOOL_MEANINGS: readonly (readonly string[])[] = [
  ["search", "find", "look", "query", "which", "who", "check", "there", "searches", "many"],
  ["create", "add", "set", "new", "start", "put", "reserve", "record", "creates", "make", "book"],
  ["send", "post", "write", "tell", "say"],
  ["update", "change", "edit", "move", "give", "updates", "reschedule"],
  ["delete", "cancel", "remove", "free", "take", "deletes"],
  ["event", "meeting", "call", "appointment"],
  ["booking", "room", "desk", "reserved", "hotel"],
  ["email", "mail", "inbox"],
  ["filter", "rule", "sort", "newsletter", "incoming", "arrive"],
  ["absence", "holiday", "vacation", "sick", "leave"],
  ["employee", "colleague", "manager", "people", "person", "team"],
  ["doc", "guide", "policy", "page", "explain", "kb", "article"],
  ["document", "slide", "deck", "spreadsheet", "file"],
  ["folder", "access", "shared"],
  ["reminder", "remind"],
  ["message", "channel", "chat"],
];

const MEANING = new Map(TOOL_MEANINGS.flatMap((group) => group.map((word) => [word, group[0]!] as const)));
const single = (word: string) => (word.length > 3 && /[^s]s$/.test(word) ? word.slice(0, -1) : word);
/** Text as the search reads it: only plural endings are removed. */
export const toolWords = (text: string): string => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).map(single).join(" ");
/** Text as the model reads it: endings removed, and words with the same meaning made equal. */
export const toolMeaning = (text: string): string => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).map((word) => MEANING.get(word) ?? MEANING.get(single(word)) ?? single(word)).join(" ");

type ToolLines = ReturnType<typeof buildIndex>;
export interface ToolIndex {
  readonly tools: readonly CatalogueTool[];
  /** One document per line of a description. */
  readonly words: ToolLines;
  readonly meaning: ToolLines;
  /** The tool that each line belongs to. */
  readonly owner: readonly number[];
}

export function indexTools(tools: readonly CatalogueTool[]): ToolIndex {
  const lines = tools.flatMap((t, tool) => t.lines.map((line) => ({ tool, text: `${t.name} ${line}` })));
  return { tools, words: buildIndex(lines.map((l) => toolWords(l.text))), meaning: buildIndex(lines.map((l) => toolMeaning(l.text))), owner: lines.map((l) => l.tool) };
}

/** Score of every tool, in catalogue order: that of its best line. */
function scoreTools(index: ToolIndex, by: "words" | "meaning", text: string): number[] {
  const scores = new Array<number>(index.tools.length).fill(0);
  for (const hit of rank(index[by], by === "words" ? toolWords(text) : toolMeaning(text))) scores[index.owner[hit.doc]!] = Math.max(scores[index.owner[hit.doc]!]!, hit.score);
  return scores;
}

/** Chance of each loaded tool, and of "no tool" as the last number. */
export function toolChances(scores: readonly number[], temperature: number = TOOL_CHOICE.temperature, noTool: number = TOOL_CHOICE.noTool): number[] {
  const powers = [...scores, noTool].map((s) => s / temperature);
  const top = Math.max(...powers);
  const weights = powers.map((p) => Math.exp(p - top));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

export interface ToolChoice {
  /** Word score of every tool, in catalogue order. */
  readonly wordScores: readonly number[];
  /** Meaning score of every tool, in catalogue order. */
  readonly meaningScores: readonly number[];
  /** Tools in the prompt, by position in the catalogue. The best search result first. */
  readonly loaded: readonly number[];
  /** Chance of each tool in `loaded`. */
  readonly chances: readonly number[];
  readonly noTool: number;
}

/** Every tool that shares a word with the request, best first. */
function searchOrder(index: ToolIndex, text: string): number[] {
  const scores = scoreTools(index, "words", text);
  return scores.flatMap((score, tool) => (score > 0 ? [tool] : [])).sort((a, b) => scores[b]! - scores[a]! || a - b);
}

/** The k tools that the word search puts first. Tools that share no word with the request are never loaded. */
export const searchTools = (index: ToolIndex, text: string, k: number): number[] => searchOrder(index, text).slice(0, k);

export function chooseTool(index: ToolIndex, text: string, design: Pick<ToolDesign, "loading" | "k">, temperature?: number): ToolChoice {
  const meaningScores = scoreTools(index, "meaning", text);
  const loaded = design.loading === "all" ? index.tools.map((_, i) => i) : searchTools(index, text, design.k);
  const chances = toolChances(loaded.map((i) => meaningScores[i]!), temperature);
  return { wordScores: scoreTools(index, "words", text), meaningScores, loaded, chances: chances.slice(0, -1), noTool: chances.at(-1)! };
}

/** Position of the tool that covers a request, or null if no tool should be used. */
export const rightTool = (index: ToolIndex, request: ToolRequest): number | null => (request.right === null ? null : index.tools.findIndex((t) => t.covers.includes(request.right!)));

export const chanceOfRight = (choice: ToolChoice, right: number | null): number => (right === null ? choice.noTool : (choice.chances[choice.loaded.indexOf(right)] ?? 0));

export interface ToolTurn {
  /** Tokens sent to the model in this step. */
  readonly sent: number;
  /** Part of `sent` that is tool definitions. */
  readonly tools: number;
  /** Part of `sent` that the provider still has from the step before. */
  readonly cached: number;
  /** Part of `cached` that is tool definitions. */
  readonly cachedTools: number;
  /** In full-price tokens. */
  readonly cost: number;
}

/**
 * Tokens of one run. `steps` lists the tools wanted in each step.
 * front: the definitions stand before the conversation, so a changed list makes everything after the change new.
 * end: definitions are added after the conversation, once each, and nothing before them changes.
 */
export function toolRunTurns(steps: readonly (readonly number[])[], sizes: readonly number[], place: "front" | "end", base: number = TOOL_CHOICE.base, perStep: number = TOOL_CHOICE.perStep, cachedPrice: number = TOOL_CHOICE.cachedPrice): ToolTurn[] {
  const size = (list: readonly number[]) => list.reduce((sum, i) => sum + sizes[i]!, 0);
  const seen = new Set<number>();
  let before: { list: readonly number[]; sent: number; tools: number } | null = null;
  return steps.map((list, step) => {
    if (place === "end") list.forEach((i) => seen.add(i));
    const tools = place === "end" ? size([...seen]) : size(list);
    const sent = tools + base + step * perStep;
    let [cached, cachedTools] = [0, 0];
    if (before) {
      const old = before.list;
      const change = list.findIndex((tool, i) => old[i] !== tool);
      if (place === "end" || (change < 0 && old.length === list.length)) [cached, cachedTools] = [before.sent, before.tools];
      else cached = cachedTools = size(list.slice(0, change < 0 ? list.length : change));
    }
    before = { list, sent, tools };
    return { sent, tools, cached, cachedTools, cost: sent - cached + cached * cachedPrice };
  });
}

export interface ToolRun {
  readonly turns: readonly ToolTurn[];
  /** Chance of the right choice in each step. */
  readonly right: readonly number[];
  readonly cost: number;
}

export interface ToolRunResult {
  /** Average chance that a step uses the right tool, or rightly none. */
  readonly right: number;
  /** Of the requests that need a tool: how often it is in the prompt. */
  readonly found: number;
  /** Chance that every step of a run is right, on average over the runs. */
  readonly whole: number;
  /** Average cost of a run, in full-price tokens. */
  readonly cost: number;
  /** One run for each request: it starts there and goes on with the requests that follow. */
  readonly runs: readonly ToolRun[];
  /** Chance of the right choice for each request, as the first step of a run. */
  readonly each: readonly number[];
  /** Different things the agent can do. Joining look-alikes does not reduce it. */
  readonly abilities: number;
  /** Tokens of all definitions together. */
  readonly definitions: number;
}

interface PreparedTools {
  readonly index: ToolIndex;
  readonly sizes: readonly number[];
  readonly meanings: readonly (readonly number[])[];
  readonly orders: readonly (readonly number[])[];
  readonly rights: readonly (number | null)[];
}
const prepared = new Map<string, PreparedTools>();
/** The slow part: scores that depend on the catalogue only. At most 80 catalogues exist. */
export function prepareTools(design: Pick<ToolDesign, "connected" | "wording" | "merged">): PreparedTools {
  const key = [design.connected, design.wording, design.merged].join();
  const known = prepared.get(key);
  if (known) return known;
  const index = indexTools(toolCatalogue(design));
  const fresh = {
    index,
    sizes: index.tools.map((t) => t.tokens),
    meanings: TOOL_REQUESTS.map((r) => scoreTools(index, "meaning", r.text)),
    orders: TOOL_REQUESTS.map((r) => searchOrder(index, r.text)),
    rights: TOOL_REQUESTS.map((r) => rightTool(index, r)),
  };
  prepared.set(key, fresh);
  return fresh;
}

const mean = (values: readonly number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** Every request starts one run, which goes on with the requests that follow it. */
export function runTools(design: ToolDesign, steps: number, temperature: number = TOOL_CHOICE.temperature): ToolRunResult {
  const { index, sizes, meanings, orders, rights } = prepareTools(design);
  const n = TOOL_REQUESTS.length;
  const append = design.loading === "append";
  const everything = sizes.map((_, i) => i);
  const lists = orders.map((order) => (design.loading === "all" ? everything : order.slice(0, design.k)));
  const chance = (r: number, loaded: readonly number[]) => {
    const chances = toolChances(loaded.map((i) => meanings[r]![i]!), temperature);
    const right = rights[r]!;
    return right === null ? chances.at(-1)! : (chances[loaded.indexOf(right)] ?? 0);
  };
  const each = lists.map((list, r) => chance(r, list));
  const runs = TOOL_REQUESTS.map((_, start): ToolRun => {
    const order = Array.from({ length: steps }, (_, i) => (start + i) % n);
    const seen = new Set<number>();
    const right = order.map((r) => {
      if (!append) return each[r]!;
      lists[r]!.forEach((i) => seen.add(i));
      return chance(r, [...seen]);
    });
    const turns = toolRunTurns(order.map((r) => lists[r]!), sizes, append ? "end" : "front");
    return { turns, right, cost: turns.reduce((sum, turn) => sum + turn.cost, 0) };
  });
  return {
    right: mean(runs.map((run) => mean(run.right))),
    found: mean(rights.flatMap((tool, r) => (tool === null ? [] : [lists[r]!.includes(tool) ? 1 : 0]))),
    whole: mean(runs.map((run) => run.right.reduce((a, b) => a * b, 1))),
    cost: mean(runs.map((run) => run.cost)),
    runs,
    each,
    abilities: index.tools.reduce((sum, t) => sum + t.covers.length, 0),
    definitions: sizes.reduce((a, b) => a + b, 0),
  };
}
