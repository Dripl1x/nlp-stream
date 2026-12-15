1. General information
======================

Tatoeba (https://tatoeba.org) is a crowdsourced database of sentences and translations.

This audio corpus contains a subset of the English sentences of Tatoeba.


2. Structure
============

/tatoeba_audio_eng
  └ /audio
  └ README.txt
  └ LICENSE.txt
  └ sentences_with_audio_eng.csv

Audio files can be found in the audio folder, which itself is divided into several subfolders. Each of the subfolders contains all audio files from a specific contributor. The name of the subfolder is the username of the contributor on Tatoeba.

Each audio file corresponds to one sentence in Tatoeba and is named after the ID of the sentence. For instance, the file 72666.mp3 corresponds to the sentence #72666: https://tatoeba.org/eng/sentences/show/72666.

You can also find the text version of the recorded sentences in the file sentences_with_audio_eng.csv. Each line in this file contains the following fields (separated by a tab):
  - ID of the sentence
  - username of the author of the audio
  - text of the sentence


3. Acknowledgments
==================

Special thanks to Tatoeba members CK, Delian, BE, Susan1430, rhys_mcg and pencil for recording the audio present in this corpus.

And extra thanks to Common Voice (http://voice.mozilla.org) for publishing and promoting this.

--

Trang Ho
November 29, 2017