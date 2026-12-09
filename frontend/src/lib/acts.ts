// The acts KaanunSathi covers. Keys are the collection names the backend router returns.

export type Act = {
  title: string;
  year: string;
  blurb: string;
  topics: string[];
  question: string; // asked when the act's card is clicked
};

export const ACTS: Record<string, Act> = {
  TheLaborAct: {
    title: "Labour Act",
    year: "2017 (2074)",
    blurb: "Rights and duties of workers and employers.",
    topics: ["Employment", "Working hours", "Leave", "Wages", "Social security"],
    question: "What are the main rights of a worker under the Labour Act?",
  },
  PassportAct: {
    title: "Passport Act",
    year: "2019 (2076)",
    blurb: "How passports are issued, used and cancelled.",
    topics: ["Types of passport", "Issuance", "Cancellation", "Offences"],
    question: "Tell me about the different types of passport in Nepal.",
  },
  ElectionCommissionAct: {
    title: "Election Commission Act",
    year: "2017 (2073)",
    blurb: "The Election Commission and how elections are run.",
    topics: ["Commission powers", "Code of conduct", "Election expenses"],
    question: "What are the functions, duties and powers of the Election Commission in Nepal?",
  },
};

// Suggested questions (from the original Streamlit FAQ sidebar): short label, full question.
export const SUGGESTIONS: { label: string; question: string }[] = [
  {
    label: "Overtime pay and working hours",
    question: "I work overtime at my office. What benefits will I get, and what are the standard working hours?",
  },
  { label: "Types of leave for workers", question: "Give me a list of provisions relating to leave." },
  {
    label: "Election code of conduct",
    question: "According to the Election Commission of Nepal, what is the Election Code of Conduct?",
  },
  {
    label: "Why a passport can be cancelled",
    question: "What might be the reasons for my passport being cancelled?",
  },
];
