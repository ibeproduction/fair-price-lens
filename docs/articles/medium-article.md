# What is this used car really worth? I trained a model on 68,011 ads to find out

**How I built Fair Price Lens, a machine learning app for used car prices in Pakistan**

Imagine you want to buy a 2015 Toyota Corolla, 1300 cc, manual. You search online and find one for PKR 27.5 lakh and another for PKR 37.5 lakh. Same model, same year, same engine. Is the first one a bargain, or is something wrong with it? Is the second one too expensive?

*This article was written with the help of an AI writing assistant. The code, data and results are public on GitHub.*

Those prices are real. In the data I used, 90% of the ads for that exact Corolla fall between those two numbers. (One lakh is 100,000 rupees.)

I built Fair Price Lens to help with this question. You enter a car's details, and it estimates a fair price, shows a likely range and explains what pushed the price up or down.

![The app says a seller asking PKR 42 lakh for this automatic 2015 Corolla is 14% above the estimate.](../../docs/images/app_estimate.png)

*The app says a seller asking PKR 42 lakh for this automatic 2015 Corolla is 14% above the estimate.*

## The problem

Used car prices in Pakistan come from negotiation. Buyers see very different prices for almost the same car and have nothing to compare them with. Sellers have the opposite problem. If they ask too much, the car doesn't sell, and if they ask too little, they lose money. Many simply ask friends or copy another ad.

But thousands of sellers publish their prices online. If a computer studies enough of those ads, it can learn what a normal price looks like for each kind of car.

## The data

I used a public Kaggle dataset called *Pakistan Used Car Prices 2023*. It has 77,878 ads from PakWheels, a large Pakistani car website. Each ad has the make, model, year, mileage, engine size, fuel, transmission, city and asking price.

Real data is messy. More than 2,600 ads had a mileage under 100 km, and 68 said the car had driven exactly 999,999 km. Those are probably numbers people typed to finish a form quickly. An algorithm can't know that. It would treat them as facts.

So I removed ads with missing prices, repeated ads and impossible values. I also removed car models with fewer than 30 ads, because nobody can learn a fair price from three examples. That left 68,011 ads, covering 125 car models from 28 brands.

Then I added a few new columns. The most useful was the car's age. I also added the distance driven per year, because 100,000 km means something different on a 3-year-old car and a 15-year-old one.

## Three models, one winner

I kept 20% of the ads hidden and trained three algorithms on the rest. The hidden ads worked like an exam with questions the models had never seen.

- **Linear Regression** is the simplest. Each detail raises or lowers the price by a fixed percentage.
- **Random Forest** builds hundreds of decision trees and averages their answers.
- **XGBoost** builds trees one after another, and each new tree tries to fix the mistakes of the earlier ones.

All three learned the logarithm of the price. This is a small trick that makes a 10% mistake matter equally on a cheap car and on a luxury one. Otherwise, a few cars worth crores would control the training.

![R² scores on the hidden ads. A score of 1.0 would be perfect, and the dashed line is my target of 0.85.](../../results/model_comparison.png)

*R² scores on the hidden ads. A score of 1.0 would be perfect, and the dashed line is my target of 0.85.*

Random Forest has the highest score in this chart, but I chose the tuned XGBoost. The R² score is strongly affected by a few very expensive cars. When I looked at the average mistake, XGBoost was better, with 8.9% against 9.3% for Random Forest. Most people are buying a normal car, so I cared more about that number.

The final model has an R² of 0.960. Half of its estimates are within 6% of the asking price, and 90% are within 20%.

## What really decides the price

I also measured which details the model depends on most.

![Age and engine size matter far more than anything else.](../../results/feature_importance.png)

*Age and engine size matter far more than anything else.*

Age came first and engine size second. Mileage was only fifth, which surprised me because buyers ask about it so much. The reason is that older cars have usually been driven more, so age already tells the model most of what mileage would.

## An app anyone can use

A model in a notebook only helps the person who made it, so I built a web app with Streamlit, a Python library for simple web apps.

It gives you a price and a likely range. If you type in the seller's price, it tells you whether that is below, inside or above the range. A chart called "Why this price?" shows how each detail changed the estimate, so you don't have to trust a number with no reason behind it. There is also a market explorer for comparing brands and seeing how prices fall with age.

![The market explorer shows how the typical price drops as cars get older.](../../docs/images/app_market.png)

*The market explorer shows how the typical price drops as cars get older.*

The other tools were pandas and NumPy for the data, scikit-learn and XGBoost for the models, and Matplotlib and Plotly for the charts.

## The difficult parts

**The price range was too confident.** I designed the range to hold 80% of real prices. When I tested it, it held only 74%. I have written this in the project's README, and making the range wider is on my list.

**Some cars were advertised twice.** I found 387 ads in the hidden set that matched a training ad on everything except the price. That is like seeing some exam questions in advance. I removed them and tested again, and the score only moved from 0.960 to 0.958.

**The saved model depended on library versions.** The first version was saved with a newer library than my Python version could use. I had to train it again with matching versions and write those versions down in the project.

## What it can't do

The model learned from asking prices, and people usually agree on a different price in the end. The ads are from 2023, so the estimates are at 2023 levels. It also knows nothing about a car's condition. It can't see an accident or a repainted door, so you still need to inspect the car.

I see it as a starting point for a negotiation. It gives you a number based on thousands of ads before you talk to the seller.

## What I learned

Cleaning the data was as important as choosing the algorithm. I also learned not to choose a model from one score, and to test every claim the app makes, including the price range.

Next, I want to train it on newer ads, add the car's condition from the ad descriptions and put the app online.

You can see the code and data, and run the app on your own computer, from GitHub: [github.com/ibeproduction/fair-price-lens](https://github.com/ibeproduction/fair-price-lens)

*Data: Pakistan Used Car Prices 2023 (Kaggle), from PakWheels ads, through [this GitHub copy](https://github.com/saddamkhan11/pakwheels-car-price-prediction).*
