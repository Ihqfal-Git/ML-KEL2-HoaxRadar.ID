---
name: ui-ux-anti-slop
description: Enforces clean, editorial, product-grade UI/UX design and blocks generic "AI slop" patterns (purple gradients, glassmorphism clutter, centered hero templates, missing edge states). Use whenever designing, building, or reviewing web apps, dashboards, or frontend interfaces.
---

# UI/UX Anti-Slop & Editorial Design Standard

Apply these rules whenever designing or building any web interface, dashboard, or frontend component.

## 1. Hard Bans (Anti-Slop Filter)
Never ship interfaces with these generic AI patterns:
- **No purple/indigo-to-cyan gradient backdrops** or glowing neon/glassmorphism cards used merely as decoration.
- **No emoji clutter** in every heading, button, or list item. Use crisp SVG/line icons (e.g., Lucide) sparingly.
- **No "3-column symmetrical feature grid"** with identical icon-title-paragraph cards on a landing page.
- **No heavy drop shadows** on every container. Prefer flat surfaces with crisp `1px` borders (`#E4E4E7` light / `#27272A` dark).
- **No single-page dumping ground**: Do not cram search, analytics, feeds, and settings onto one scrolling page.

## 2. Layout & Information Architecture
- **Sidebar-First for Web Apps & Dashboards:**
  - Fixed left sidebar (`w-60` / 240px on desktop) with clear section grouping.
  - One primary task per view (*Cek Fakta AI*, *Arsip Klarifikasi*, *Tren & Statistik*, *Model & Dataset*).
- **Generous Whitespace & Hierarchy:**
  - Use `max-w-5xl mx-auto px-6 py-8` for reading/feeds.
  - Establish clear visual weight: 1 primary action per screen, secondary actions muted.

## 3. Typography & Color System
- **Font:** `Inter` (Google Fonts) for UI controls, tables, and editorial readability.
- **Neutral Canvas + Semantic Status Colors:**
  - Light canvas: `#F9F9FB` (cards `#FFFFFF`, border `border-zinc-200`, text `text-zinc-900`, muted `text-zinc-500`).
  - Use `TOPIC_BADGE_CLASSES` from `app/core/config.py` for consistent topic badges across all pages.

## 4. Mandatory Product States (Finish Gate)
Every interactive view must handle all 4 states cleanly:
1. **Empty State:** Helpful prompt or quick-start examples when no data/input is present.
2. **Loading State:** Subtle skeleton or spinner—never freeze silently.
3. **Error State:** Clear, human-readable message with a retry action.
4. **Success / Result State:** Scannable hierarchy (badge, primary answer, supporting evidence).

