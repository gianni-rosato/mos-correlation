#!/bin/bash -eu

mkdir -p assets
cd assets || exit 1

wget https://cloudinary-marketing-res.cloudinary.com/raw/upload/v1682016903/CID22_validation_set_annotations.zip
wget https://cloudinary-marketing-res.cloudinary.com/raw/upload/v1682006242/CID22_validation_set.zip

unzip -n ./CID22_validation_set_annotations.zip
unzip -n ./CID22_validation_set.zip

rm -f ./CID22_validation_set_annotations.zip
rm -f ./CID22_validation_set.zip
rm -f ./CID22_validation_set/CID22_validation_set.csv

find . -name "*.jpg" | parallel djpegli {} {.}.png
find . -name "*.jpg" -execdir rm {} \;
sed -i 's/\.jpg/\.png/g' CID22_validation_set.csv
