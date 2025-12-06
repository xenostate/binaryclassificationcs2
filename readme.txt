HOW TO RUN THE CODE:
1. You need a Steam account, log in using the browser
Open developer tools -> Cookies tab -> steamcommunity.com -> find fields sessionId and steamLoginSecure -> input them into the steam_cookies.txt file

2. For training the model and getting predictions
    A. Separately train the model and do the predictions(Can train the model on one item, and try to predict the other item): steamp.py - change the item name to the one you want to train on, predict.py - change the item name to the one you want to predict on

    B. Training and predicting on the same item: run combined.py, input the item name

3. How to input item name correctly:

example: AK-47 | Redline (Minimal Wear)

First is a name of the gun, then divider |, then skin name, then quality

List of qualities:
Factory New
Minimal Wear
Field-Tested
Well-Worn
Battle-Scarred
