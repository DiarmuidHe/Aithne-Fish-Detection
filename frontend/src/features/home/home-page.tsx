import * as React from 'react';

import { LinkButton } from '@/components/base/button';
import { ThemeToggle } from '@/components/layout/theme';
import { AithneMark } from '@/icons';

import detections from './images/detections.jpg';
import review from './images/review.jpg';
import tracks from './images/tracks.jpg';
import styles from './home.module.css';

/** The only page a visitor without an account can see. It makes no API requests. */
export function HomePage() {
  React.useEffect(() => {
    document.title = 'Aithne – Fish monitoring for underwater video';
  }, []);

  return (
    <div className={styles.page}>
      <header className={styles.bar}>
        <span className={styles.brand}>
          <AithneMark />
          Aithne
        </span>
        <span className={styles.barActions}>
          <ThemeToggle />
          <LinkButton to="/login" variant="primary">
            Sign in
          </LinkButton>
        </span>
      </header>

      <main>
        <section className={styles.intro}>
          <h1 className={styles.headline}>Find and count the fish in underwater video</h1>
          <p className={styles.lead}>
            Aithne watches recordings and live underwater cameras, follows each fish it finds, and
            gives you the evidence to check every one before it counts.
          </p>
        </section>

        <figure className={styles.hero}>
          <img
            src={detections}
            width={1600}
            height={900}
            alt="A frame of underwater video from Galway Bay with a coloured box, track number and confidence score drawn around each fish."
          />
          <figcaption>
            Detections on a SmartBay Observatory recording from Galway Bay. Each box is one tracked
            fish and how confident the detector is.
          </figcaption>
        </figure>

        <section className={styles.row}>
          <img src={tracks} width={780} height={585} loading="lazy"
            alt="Close view of several fish, each with its own numbered box." />
          <div>
            <h2>Follow each fish, not each frame</h2>
            <p>
              Upload an MP4, MOV, AVI or MKV file, or start a session on a live camera. Detections
              are joined into tracks, so a fish that stays in view for ten seconds is one passage
              rather than a hundred boxes.
            </p>
          </div>
        </section>

        <section className={styles.row} data-flip="">
          <img src={review} width={780} height={585} loading="lazy"
            alt="A group of overlapping fish with separate boxes and confidence scores." />
          <div>
            <h2>Check the result yourself</h2>
            <p>
              Accept, reject or flag each track against its own short clip. Ask for a species
              suggestion, compare it with reference photos, or name the fish yourself. Your
              decisions are kept apart from the detector&rsquo;s, so nothing is overwritten.
            </p>
            <p>
              When you are done, export the tracks as CSV or save the video with its boxes drawn on.
            </p>
          </div>
        </section>

        <section className={styles.private}>
          <h2>Your footage stays yours</h2>
          <p>
            Recordings, tracks and exports belong to the account that made them. Nobody else who
            signs in can see them.
          </p>
          <LinkButton to="/login" variant="primary">
            Sign in
          </LinkButton>
        </section>
      </main>

      <footer className={styles.footer}>
        Images: Marine Institute, SmartBay Observatory,{' '}
        <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer noopener">
          CC BY 4.0
        </a>
        , cropped, with detections added by Aithne.
      </footer>
    </div>
  );
}
