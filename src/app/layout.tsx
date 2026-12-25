import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'SehatYaar · Sehat Scan (30-Second Vital Scan)',
  description:
    '100% on-device 30-second facial rPPG & fingertip PPG vital signs screening for SehatYaar pre-video-consultation triage.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
