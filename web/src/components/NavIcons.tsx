/** 18px line icons for the sidebar (decorative; every item also has a text label). */
const common = {
  width: 18,
  height: 18,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

export const NavIcon = {
  live: () => (
    <svg {...common}>
      <path d="M3 12h3l3-7 4 14 3-7h5" />
    </svg>
  ),
  wars: () => (
    <svg {...common}>
      <path d="M4 7h11l-3-3M20 17H9l3 3" />
    </svg>
  ),
  trending: () => (
    <svg {...common}>
      <path d="M3 17l6-6 4 4 8-8M15 7h6v6" />
    </svg>
  ),
  analytics: () => (
    <svg {...common}>
      <path d="M4 20V10M10 20V4M16 20v-7M22 20H2" />
    </svg>
  ),
  model: () => (
    <svg {...common}>
      <circle cx="6" cy="6" r="2.5" />
      <circle cx="18" cy="6" r="2.5" />
      <circle cx="12" cy="18" r="2.5" />
      <path d="M8 7.5l3 8M16 7.5l-3 8M8.5 6h7" />
    </svg>
  ),
  health: () => (
    <svg {...common}>
      <path d="M12 20s-7-4.5-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.5-7 10-7 10z" />
    </svg>
  ),
  menu: () => (
    <svg {...common}>
      <path d="M4 7h16M4 12h16M4 17h16" />
    </svg>
  ),
  close: () => (
    <svg {...common}>
      <path d="M6 6l12 12M18 6L6 18" />
    </svg>
  ),
};
