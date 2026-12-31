import {
  Calculator,
  FileText,
  Braces,
  ChartNoAxesColumn,
  ArrowLeftRight,
  Table2,
  WholeWord,
  TextSearch,
  ListOrdered,
  Hash,
  ShieldCheck,
  ScrollText,
  Link,
} from "lucide-react";
export const examples = [
  {
    title: "Analyze data",
    label: "Explore a CSV or list",
    icon: ChartNoAxesColumn,
    tone: "teal",
    prompt:
      "Analyze CSV:\nMonth,Orders,Revenue\nJanuary,42,6300\nFebruary,55,9625\nMarch,68,11900\nApril,74,13320",
  },
  {
    title: "Summarize text",
    label: "Extract key points",
    icon: FileText,
    tone: "lilac",
    prompt:
      "Summarize: An agent runtime controls the tools an AI model can use. A failed read can often be repeated safely. A missing receipt after a payment is more complicated. The payment may already have gone through. SHAR stops duplicate attempts when an action is unsafe to repeat. Verification checks whether the returned result meets the goal.",
  },
  {
    title: "Format JSON",
    label: "Clean up raw data",
    icon: Braces,
    tone: "blue",
    prompt:
      'Format JSON: {"project":"SHAR","tools":["verify","retry","fallback"],"policy":{"max_retries":2,"idempotent":true}}',
  },
  {
    title: "Test recovery",
    label: "Simulate a failure",
    icon: ShieldCheck,
    tone: "peach",
    prompt: "Calculate 18% of 12500",
    inject: true,
  },
  {
    title: "Calculate",
    icon: Calculator,
    tone: "blue",
    prompt: "Calculate (1450 + 550) * 1.18",
  },
  {
    title: "Convert units",
    icon: ArrowLeftRight,
    tone: "teal",
    prompt: "Convert 12 miles to km",
  },
  {
    title: "Number statistics",
    icon: Hash,
    tone: "lilac",
    prompt: "Analyze: 10, 15, 30, 30, 40, 65",
  },
  {
    title: "Convert CSV to JSON",
    icon: Table2,
    tone: "peach",
    prompt: "CSV to JSON:\nCity,Score\nPune,83\nMumbai,91",
  },
  {
    title: "Sort and deduplicate",
    icon: ListOrdered,
    tone: "teal",
    prompt:
      "Sort and remove duplicates: Python, React, Java, Python, TypeScript",
  },
  {
    title: "Count words",
    icon: WholeWord,
    tone: "blue",
    prompt: "Count words: A good recovery policy knows when to stop.",
  },
  {
    title: "Extract addresses",
    icon: TextSearch,
    tone: "lilac",
    prompt:
      "Extract emails: One test address is team@example.org and another is info@example.org.",
  },
  {
    title: "Find keywords",
    icon: TextSearch,
    tone: "peach",
    prompt:
      "Find keywords: A retry policy protects a runtime. The runtime checks the retry budget before each new attempt.",
  },
  {
    title: "Analyze logs",
    icon: ScrollText,
    tone: "teal",
    prompt:
      "Analyze logs:\nINFO Started\nWARN Connection lost\nERROR Request timed out\nINFO Recovered",
  },
  {
    title: "Extract links",
    icon: Link,
    tone: "blue",
    prompt: "Extract URLs: Visit https://example.org for details.",
  },
  {
    title: "Minify JSON",
    icon: Braces,
    tone: "lilac",
    prompt: 'Minify JSON: { "verified" : true }',
  },
];
