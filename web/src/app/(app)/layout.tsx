import { AppShell } from "@/components/AppShell";

/** Every screen: sidebar shell. Console pages are dark; Trending switches its own
 *  main area to the newsroom theme. */
export default function AppLayout({ children }: LayoutProps<"/">) {
  return <AppShell>{children}</AppShell>;
}
