# YouTube Demo Video — Script & Upload Kit

## Title options (pick one)
1. Twitter Sentiment Analysis with LSTM | Deep Learning Project 02 | Live Demo
2. RNN vs LSTM — Which Reads Tweets Better? | Sentiment Analysis Project
3. I Built a Tweet Sentiment Analyzer (PyTorch + Vercel) | University Project

## Thumbnail text
`RNN vs LSTM` + `78.2% Accuracy` + tweet/sentiment visual

## Script (2–3 minutes)

**[0:00 – Hook]**
"Assalam-o-Alaikum! Can a neural network read a tweet and tell if the
customer is happy, neutral, or angry? In this video I'll show my Deep
Learning Project 02 — Twitter Sentiment Analysis using RNN and LSTM."

**[0:15 – Problem & dataset]**
"Companies receive thousands of tweets every day. Reading them manually is
impossible. I used the Twitter US Airline Sentiment dataset — 14,640 real
tweets about six US airlines, labelled positive, neutral, or negative.
One challenge: 63% of tweets are negative, so the data is imbalanced."

**[0:40 – Approach]**
"I cleaned the text, built a 5,030-word vocabulary, and trained two models
with the same architecture — embedding layer, 128-unit recurrent layer,
dropout, and a 3-class output. The only difference: Simple RNN versus LSTM.
I used balanced class weights so the minority classes are not ignored."

**[1:10 – Results]**
"On the held-out test set, the RNN reached 74.5% accuracy. The LSTM did
better — 78.2% accuracy and 0.727 macro-F1 — because its gates remember
context over longer sequences. Here are the training curves and confusion
matrix. Neutral is the hardest class, which makes sense: neutral tweets
sit between the two extremes."

**[1:45 – Live demo]**
"Now the live web app, deployed on Vercel. Let me type a happy tweet…
Positive, high confidence. A complaint about a delayed flight… Negative.
And a simple question about a gate number… Neutral. The app shows
confidence scores for all three classes."

**[2:20 – Links & closing]**
"Complete code, report, and presentation are on my GitHub — link in the
description. The live demo link is also there, try it yourself. If you
found this useful, like, share, and subscribe to TechTrioPK for more tech
and AI projects. Allah Hafiz!"

## Description (paste-ready — replace placeholder URLs)

Twitter Sentiment Analysis using RNN & LSTM | Deep Learning Project 02

In this video I present my university Deep Learning project: classifying
tweets as Positive, Neutral, or Negative. I trained and compared a Simple
RNN vs an LSTM on 14,640 tweets (Twitter US Airline Sentiment dataset).
LSTM won with 78.2% test accuracy and is deployed in a live web app on Vercel.

🔗 Live demo app:
https://twitter-sentiment-analysis-rnn-lstm.vercel.app

💻 GitHub repository (code, report, presentation):
https://github.com/rafaqatali-dev/Twitter-Sentiment-Analysis-RNN-LSTM

📊 Dataset:
https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

⏱ Timestamps:
00:00 Introduction
00:15 Problem & dataset
00:40 Approach — RNN vs LSTM
01:10 Results
01:45 Live demo
02:20 Links & closing

#SentimentAnalysis #LSTM #RNN #DeepLearning #NLP #PyTorch #TechTrioPK

## Recording checklist
- [ ] Record screen: presentation slides → results → live Vercel web app demo
- [ ] Test 3 tweets live (positive / negative / neutral examples in app.py)
- [ ] Upload, then paste the YouTube URL into README.md + LinkedIn post
- [ ] Pin a comment with GitHub + live app links
